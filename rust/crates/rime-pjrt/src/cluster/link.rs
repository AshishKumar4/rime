//! Control messages for graph construction and the host interpreter's
//! tensor exchanges. Only client creation borrows PJRT's store. As with
//! JAX's distributed service, all processes share a trusted network.
//! Each process has one ordered connection, independent of how many
//! executables or local ranks are making progress.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak, mpsc};
use std::thread::Builder;

use super::Store;
use crate::exchange::{Gathered, Meetings, Message};
use crate::Error;

type Id = (String, u64);

pub(crate) struct Question {
    pub(crate) session: Id,
    pub(crate) owners: Vec<i32>,
    pub(crate) ticket: u64,
    pub(crate) rank: u32,
    pub(crate) message: Message,
}

pub(crate) struct Answer {
    pub(crate) ticket: u64,
    pub(crate) values: Vec<Vec<u8>>,
    pub(crate) error: Option<String>,
    pub(crate) lost: Option<i32>,
}

fn lock<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn io(why: std::io::Error) -> Error {
    Error::unavailable(format!("distributed PJRT connection: {why}"))
}

fn closed() -> Error { Error::unavailable("the distributed PJRT connection closed") }

fn receive(mut socket: &TcpStream) -> Result<Vec<u8>, Error> {
    let mut size = [0; 8];
    socket.read_exact(&mut size).map_err(io)?;
    let size = usize::try_from(u64::from_le_bytes(size)).map_err(|_| Error::exhausted("message size"))?;
    let mut bytes = crate::eval::zeroed(size)?;
    socket.read_exact(&mut bytes).map_err(io)?;
    Ok(bytes)
}

fn write(mut socket: &TcpStream, bytes: &[u8]) -> Result<(), Error> {
    socket.write_all(&(bytes.len() as u64).to_le_bytes()).map_err(io)?;
    socket.write_all(bytes).map_err(io)
}

/// The hub never waits for a caller to take an answer. A stalled
/// connection must not block a meeting on another connection.
struct Hub {
    rooms: HashMap<Id, (Vec<i32>, Meetings)>,
    left: HashSet<i32>,
    clients: HashMap<i32, mpsc::Sender<Answer>>,
}

impl Hub {
    fn disconnect(&mut self, process: i32, failed: bool) {
        if !self.left.insert(process) { return; }
        self.clients.remove(&process);
        if failed {
            for peer in self.clients.values() {
                let _ = peer.send(Answer { ticket: 0, values: vec![], error: None, lost: Some(process) });
            }
        }
        self.rooms.retain(|_, (owners, state)| {
            if !owners.contains(&process) { return true; }
            state.fail(closed());
            false
        });
    }

    fn serve(hub: &Mutex<Self>, process: i32, socket: &TcpStream, answers: mpsc::Sender<Answer>) -> Result<(), Error> {
        loop {
            let q = Question::decode(&receive(socket)?)?;
            if q.owners.get(q.rank as usize) != Some(&process) {
                return Err(Error::invalid("a process sent a message for another's rank"));
            }
            let send = answers.clone();
            let ticket = q.ticket;
            let reply = move |outcome: Gathered| {
                let (values, error) = match outcome {
                    Ok(all) => (all.into_iter().map(Arc::unwrap_or_clone).collect(), None),
                    Err(why) => (vec![], Some(why.message)),
                };
                let _ = send.send(Answer { ticket, values, error, lost: None });
            };
            let mut hub = lock(hub);
            if let Message::Lost(id) = q.message {
                hub.disconnect(id, true);
                continue;
            }
            if matches!(q.message, Message::Goodbye) {
                hub.disconnect(process, false);
                return Ok(());
            }
            if q.owners.iter().any(|id| hub.left.contains(id)) {
                if matches!(q.message, Message::Gather { .. }) { reply(Err(closed())); }
                continue;
            }
            let (_, room) = hub.rooms.entry(q.session.clone()).or_insert_with(|| {
                let room = Meetings::new(q.owners.len());
                (q.owners, room)
            });
            room.accept(q.rank, q.message, Box::new(reply));
            if room.done() { hub.rooms.remove(&q.session); }
        }
    }

    fn accept(listener: TcpListener, count: i32, cookie: [u8; 32]) -> Result<(), Error> {
        let hub = Arc::new(Mutex::new(Self { rooms: HashMap::new(), left: HashSet::new(), clients: HashMap::new() }));
        let mut joined = HashSet::new();
        for _ in 0..count {
            let (mut stream, _) = listener.accept().map_err(io)?;
            let mut job = [0; 32];
            stream.read_exact(&mut job).map_err(io)?;
            let mut id = [0; 4];
            stream.read_exact(&mut id).map_err(io)?;
            let process = i32::from_le_bytes(id);
            if job != cookie || !(0..count).contains(&process) || !joined.insert(process) {
                return Err(Error::invalid("invalid distributed participant"));
            }
            stream.set_nodelay(true).map_err(io)?;
            let (send, answers) = mpsc::channel::<Answer>();
            lock(&hub).clients.insert(process, send.clone());
            let (reader, peer) = (hub.clone(), stream.try_clone().map_err(io)?);
            Builder::new().name("rime-meet".into()).spawn(move || {
                if Self::serve(&reader, process, &peer, send).is_err() {
                    lock(&reader).disconnect(process, true);
                }
            }).map_err(io)?;
            Builder::new().name("rime-reply".into()).spawn(move || {
                for answer in answers {
                    if answer.encode().and_then(|bytes| write(&stream, &bytes)).is_err() {
                        let _ = stream.shutdown(Shutdown::Both);
                        break;
                    }
                }
            }).map_err(io)?;
        }
        Ok(())
    }
}

/// The hub issues every ready group's replies while holding its meeting
/// lock. Each process consumes its subsequence in that order. Releasing
/// a grant acknowledges *enqueue*, never device completion.
pub struct Permit {
    queue: Arc<(Mutex<u64>, Condvar)>,
    issue: u64,
}

impl Permit {
    fn wait(&self) {
        let (head, changed) = &*self.queue;
        drop(changed.wait_while(lock(head), |turn| *turn != self.issue).unwrap_or_else(PoisonError::into_inner));
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let (head, changed) = &*self.queue;
        *lock(head) += 1;
        changed.notify_all();
    }
}

type Response = (Gathered, Option<Permit>);
pub(super) type Submission = Result<(Vec<Arc<Vec<u8>>>, Option<Permit>), Error>;

struct Subscription {
    // An enqueued GPU call can outlive its frontend executable.
    _link: Arc<Link>,
    processes: Vec<i32>,
    stop: Box<dyn Fn() + Send + Sync>,
}

#[derive(Default)]
struct Calls {
    next: u64,
    issued: u64,
    queue: Arc<(Mutex<u64>, Condvar)>,
    waiting: HashMap<u64, (bool, mpsc::Sender<Response>)>,
    error: Option<Error>,
    lost: HashSet<i32>,
    watching: Vec<Weak<Subscription>>,
}

impl Calls {
    fn lost(&mut self, process: Option<i32>) -> Vec<Arc<Subscription>> {
        if let Some(id) = process { self.lost.insert(id); }
        let mut stop = Vec::new();
        self.watching.retain(|weak| {
            let Some(program) = weak.upgrade() else { return false };
            if process.is_some_and(|id| !program.processes.contains(&id)) { return true; }
            stop.push(program);
            false
        });
        stop
    }

    fn stop(&mut self, why: Error) {
        for (_, (_, send)) in self.waiting.drain() { let _ = send.send((Err(why.clone()), None)); }
        self.error = Some(why);
    }

    fn deliver(state: &Mutex<Self>, stream: &TcpStream) -> Result<(), Error> {
        loop {
            let Answer { ticket, values, error, lost } = Answer::decode(&receive(stream)?)?;
            if let Some(id) = lost {
                let affected = lock(state).lost(Some(id));
                for program in affected { (program.stop)(); }
                continue;
            }
            let mut calls = lock(state);
            let (ordered, send) = calls.waiting.remove(&ticket).ok_or_else(|| Error::invalid("unsolicited PJRT answer"))?;
            let permit = (ordered && error.is_none()).then(|| {
                let issue = calls.issued;
                calls.issued += 1;
                Permit { issue, queue: calls.queue.clone() }
            });
            drop(calls);
            let value = match error {
                Some(why) => Err(Error::invalid(why)),
                None => Ok(values.into_iter().map(Arc::new).collect()),
            };
            let _ = send.send((value, permit));
        }
    }
}

pub(super) struct Link {
    stream: Mutex<TcpStream>,
    calls: Arc<Mutex<Calls>>,
    process: i32,
}

impl Link {
    pub(super) fn lost(&self, id: i32) {
        let affected = lock(&self.calls).lost(Some(id));
        for program in affected { (program.stop)(); }
        let _ = self.post(Question {
            session: (String::new(), 0), owners: vec![self.process], rank: 0, ticket: 0, message: Message::Lost(id),
        });
    }

    pub(super) fn watch(self: &Arc<Self>, processes: Vec<i32>, stop: impl Fn() + Send + Sync + 'static) -> Arc<dyn Send + Sync> {
        let program = Arc::new(Subscription { _link: self.clone(), processes, stop: Box::new(stop) });
        let mut calls = lock(&self.calls);
        calls.watching.retain(|weak| weak.strong_count() != 0);
        if calls.error.is_some() || program.processes.iter().any(|id| calls.lost.contains(id)) {
            drop(calls);
            (program.stop)();
        } else {
            calls.watching.push(Arc::downgrade(&program));
        }
        program
    }

    pub(super) fn open(process: i32, count: i32, addresses: &[IpAddr], store: &dyn Store) -> Result<Self, Error> {
        const ENDPOINT: &str = "rime/meetings";
        let (port, cookie) = if process == 0 {
            let bind = match addresses {
                [only] => *only,
                _ if addresses.iter().any(IpAddr::is_ipv6) => IpAddr::V6(Ipv6Addr::UNSPECIFIED),
                _ => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            };
            let listener = TcpListener::bind((bind, 0)).map_err(io)?;
            let port = listener.local_addr().map_err(io)?.port();
            let mut cookie = [0; 32];
            std::fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(&mut cookie)).map_err(io)?;
            let mut value = cookie.to_vec();
            value.extend_from_slice(&port.to_le_bytes());
            store.put(ENDPOINT, &value)?;
            Builder::new().name("rime-join".into()).spawn(move || Hub::accept(listener, count, cookie)).map_err(io)?;
            (port, cookie)
        } else {
            let value = store.get(ENDPOINT)?;
            let invalid = || Error::invalid("invalid process coordinator address");
            let (cookie, rest) = value.split_first_chunk::<32>().ok_or_else(invalid)?;
            let port = u16::from_le_bytes(rest.try_into().map_err(|_| invalid())?);
            (port, *cookie)
        };
        let endpoints: Vec<_> = addresses.iter().map(|&ip| SocketAddr::new(ip, port)).collect();
        let mut stream = TcpStream::connect(endpoints.as_slice()).map_err(io)?;
        stream.set_nodelay(true).map_err(io)?;
        stream.write_all(&cookie).map_err(io)?;
        stream.write_all(&process.to_le_bytes()).map_err(io)?;
        let calls = Arc::new(Mutex::new(Calls::default()));
        let state = calls.clone();
        let reader = stream.try_clone().map_err(io)?;
        Builder::new().name("rime-answers".into()).spawn(move || {
            if let Err(why) = Calls::deliver(&state, &reader) {
                lock(&state).stop(why);
                let _ = reader.shutdown(Shutdown::Both);
                let affected = lock(&state).lost(None);
                for program in affected { (program.stop)(); }
            }
        }).map_err(io)?;
        Ok(Self { stream: Mutex::new(stream), calls, process })
    }

    fn post(&self, q: Question) -> Result<(), Error> {
        let bytes = q.encode()?;
        let stream = lock(&self.stream);
        write(&stream, &bytes).inspect_err(|why| {
            lock(&self.calls).stop(why.clone());
            let _ = stream.shutdown(Shutdown::Both);
        })
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // A clean shutdown follows the last marker. It retires future
        // meetings without aborting peers still collecting their events.
        let bye = Question {
            session: (String::new(), 0), owners: vec![self.process], ticket: 0, rank: 0, message: Message::Goodbye,
        };
        let stream = self.stream.get_mut().unwrap_or_else(PoisonError::into_inner);
        let _ = bye.encode().and_then(|bytes| write(stream, &bytes));
        let _ = stream.shutdown(Shutdown::Write);
    }
}

#[derive(Clone)]
pub(crate) struct Session {
    link: Arc<Link>,
    id: Id,
    owners: Vec<i32>,
}

impl Session {
    pub(super) fn new(link: Arc<Link>, id: Id, owners: Vec<i32>) -> Self { Self { link, id, owners } }

    fn post(&self, rank: u32, message: Message, ticket: u64) -> Result<(), Error> {
        self.link.post(Question { session: self.id.clone(), owners: self.owners.clone(), ticket, rank, message })
    }

    pub(crate) fn notify(&self, rank: u32, message: Message) {
        let _ = self.post(rank, message, 0);
    }

    pub(crate) fn gather(&self, rank: u32, message: Message) -> Gathered {
        self.submit(rank, message, false).map(|(all, _)| all)
    }

    pub(super) fn submit(
        &self, rank: u32, message: Message, ordered: bool,
    ) -> Submission {
        let (send, receive) = mpsc::channel();
        let ticket = {
            let mut state = lock(&self.link.calls);
            if let Some(why) = &state.error { return Err(why.clone()); }
            let ticket = state.next;
            state.next += 1;
            state.waiting.insert(ticket, (ordered, send));
            ticket
        };
        self.post(rank, message, ticket)?;
        let (all, permit) = receive.recv().map_err(|_| closed())?;
        if let Some(grant) = &permit { grant.wait(); }
        Ok((all?, permit))
    }
}
