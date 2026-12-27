//! Control messages for graph construction and the host interpreter's
//! tensor exchanges. Only client creation borrows PJRT's store. As with
//! JAX's distributed service, all processes share a trusted network.
//! Each process has one ordered connection, independent of how many
//! executables or local ranks are making progress.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::Builder;

use super::Store;
use crate::exchange::{Gathered, Meetings, Message};
use crate::Error;

type Id = (String, u64);

pub(crate) struct Question {
    pub(crate) session: Id,
    pub(crate) count: usize,
    pub(crate) ticket: u64,
    pub(crate) rank: u32,
    pub(crate) message: Message,
}

pub(crate) struct Answer {
    pub(crate) ticket: u64,
    pub(crate) values: Vec<Vec<u8>>,
    pub(crate) error: Option<String>,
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
    rooms: HashMap<Id, Meetings>,
    sockets: Vec<Arc<TcpStream>>,
    closed: bool,
}

impl Hub {
    fn stop(&mut self) {
        self.closed = true;
        for socket in self.sockets.drain(..) { let _ = socket.shutdown(Shutdown::Both); }
        self.rooms.clear();
    }

    fn serve(hub: &Mutex<Self>, socket: &TcpStream, answers: mpsc::Sender<Answer>) -> Result<(), Error> {
        loop {
            let q = Question::decode(&receive(socket)?)?;
            let send = answers.clone();
            let ticket = q.ticket;
            let reply = move |outcome: Gathered| {
                let (values, error) = match outcome {
                    Ok(all) => (all.into_iter().map(Arc::unwrap_or_clone).collect(), None),
                    Err(why) => (vec![], Some(why.message)),
                };
                let _ = send.send(Answer { ticket, values, error });
            };
            let mut hub = lock(hub);
            if hub.closed { return Err(closed()); }
            let room = hub.rooms.entry(q.session.clone()).or_insert_with(|| Meetings::new(q.count));
            room.accept(q.rank, q.message, Box::new(reply));
            if room.done() { hub.rooms.remove(&q.session); }
        }
    }

    fn accept(listener: TcpListener, count: i32, cookie: [u8; 32]) -> Result<(), Error> {
        let hub = Arc::new(Mutex::new(Self { rooms: HashMap::new(), sockets: vec![], closed: false }));
        let connect = || {
            for _ in 0..count {
                let (mut stream, _) = listener.accept().map_err(io)?;
                let mut job = [0; 32];
                stream.read_exact(&mut job).map_err(io)?;
                if job != cookie { return Err(Error::invalid("a process joined another distributed job")); }
                stream.set_nodelay(true).map_err(io)?;
                let stream = Arc::new(stream);
                let mut state = lock(&hub);
                if state.closed { return Err(closed()); }
                state.sockets.push(stream.clone());
                drop(state);
                let (send, answers) = mpsc::channel::<Answer>();
                let (reader, peer) = (hub.clone(), stream.clone());
                Builder::new().name("rime-meet".into()).spawn(move || {
                    if Self::serve(&reader, &peer, send).is_err() { lock(&reader).stop(); }
                }).map_err(io)?;
                let writer = hub.clone();
                Builder::new().name("rime-reply".into()).spawn(move || {
                    for answer in answers {
                        if answer.encode().and_then(|bytes| write(&stream, &bytes)).is_err() {
                            lock(&writer).stop();
                            break;
                        }
                    }
                }).map_err(io)?;
            }
            Ok(())
        };
        let result = connect();
        if result.is_err() { lock(&hub).stop(); }
        result
    }
}

#[derive(Default)]
struct Calls {
    next: u64,
    waiting: HashMap<u64, mpsc::Sender<Gathered>>,
    error: Option<Error>,
}

impl Calls {
    fn stop(&mut self, why: Error) {
        for (_, send) in self.waiting.drain() { let _ = send.send(Err(why.clone())); }
        self.error = Some(why);
    }

    fn deliver(state: &Mutex<Self>, stream: &TcpStream) -> Result<(), Error> {
        loop {
            let Answer { ticket, values, error } = Answer::decode(&receive(stream)?)?;
            let send = lock(state).waiting.remove(&ticket).ok_or_else(|| Error::invalid("unsolicited PJRT answer"))?;
            let value = match error {
                Some(why) => Err(Error::invalid(why)),
                None => Ok(values.into_iter().map(Arc::new).collect()),
            };
            let _ = send.send(value);
        }
    }
}

pub(super) struct Link {
    stream: Mutex<TcpStream>,
    calls: Arc<Mutex<Calls>>,
}

impl Link {
    pub(super) fn open(process: i32, count: i32, one_host: bool, store: &dyn Store) -> Result<Self, Error> {
        const ENDPOINT: &str = "rime/meetings";
        let (addr, cookie) = if process == 0 {
            let host = if one_host { "127.0.0.1".to_owned() } else {
                std::fs::read_to_string("/proc/sys/kernel/hostname").map_err(io)?
            };
            let listener = TcpListener::bind((host.trim(), 0)).map_err(io)?;
            let addr = listener.local_addr().map_err(io)?;
            let mut cookie = [0; 32];
            std::fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(&mut cookie)).map_err(io)?;
            let mut value = cookie.to_vec();
            value.extend_from_slice(addr.to_string().as_bytes());
            store.put(ENDPOINT, &value)?;
            Builder::new().name("rime-join".into()).spawn(move || Hub::accept(listener, count, cookie)).map_err(io)?;
            (addr, cookie)
        } else {
            let value = store.get(ENDPOINT)?;
            let invalid = || Error::invalid("invalid process coordinator address");
            let (cookie, rest) = value.split_first_chunk::<32>().ok_or_else(invalid)?;
            let addr = std::str::from_utf8(rest).ok().and_then(|addr| addr.parse::<SocketAddr>().ok());
            (addr.ok_or_else(invalid)?, *cookie)
        };
        let mut stream = TcpStream::connect(addr).map_err(io)?;
        stream.set_nodelay(true).map_err(io)?;
        stream.write_all(&cookie).map_err(io)?;
        let calls = Arc::new(Mutex::new(Calls::default()));
        let state = calls.clone();
        let reader = stream.try_clone().map_err(io)?;
        Builder::new().name("rime-answers".into()).spawn(move || {
            if let Err(why) = Calls::deliver(&state, &reader) {
                lock(&state).stop(why);
                let _ = reader.shutdown(Shutdown::Both);
            }
        }).map_err(io)?;
        Ok(Self { stream: Mutex::new(stream), calls })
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
        let stream = self.stream.get_mut().unwrap_or_else(PoisonError::into_inner);
        let _ = stream.shutdown(Shutdown::Both);
    }
}

pub(crate) struct Session {
    link: Arc<Link>,
    id: Id,
    count: usize,
}

impl Session {
    pub(super) fn new(link: Arc<Link>, id: Id, count: usize) -> Self { Self { link, id, count } }

    pub(crate) fn leave(&self, rank: u32, message: Message) {
        let _ = self.link.post(Question { session: self.id.clone(), count: self.count, ticket: 0, rank, message });
    }

    pub(crate) fn gather(&self, rank: u32, message: Message) -> Gathered {
        let (send, receive) = mpsc::channel();
        let ticket = {
            let mut state = lock(&self.link.calls);
            if let Some(why) = &state.error { return Err(why.clone()); }
            let ticket = state.next;
            state.next += 1;
            state.waiting.insert(ticket, send);
            ticket
        };
        self.link.post(Question { session: self.id.clone(), count: self.count, ticket, rank, message })?;
        receive.recv().map_err(|_| closed())?
    }
}
