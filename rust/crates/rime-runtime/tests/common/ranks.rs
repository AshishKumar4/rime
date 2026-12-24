//! Ranks that run steps together, each a thread with a device of its own, which give each other bytes as a launcher's
//! own channel would.
#![allow(dead_code, reason = "each test program uses its part")]

use std::io;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use rime_runtime::{BufferDType, Communicator, CommunicatorId, Gpu, Graph, RuntimeError, Step, Stream, Tensor};

/// How ranks give each other bytes, as a launcher's own channel would. Whoever is missing makes it fail.
#[derive(Default)]
struct Channel {
    /// What each rank gave, by round and rank.
    rounds: Mutex<Vec<Vec<Option<Vec<u8>>>>>,
    given: Condvar,
}

pub struct Rank<'a> {
    pub number: usize,
    pub ranks: usize,
    pub gpu: Gpu,
    pub stream: Stream,
    round: usize,
    channel: &'a Channel,
}

/// Runs `rank` for each of `ranks` ranks at once, and returns what each made.
pub fn on_ranks<T: Send>(ranks: usize, rank: impl Fn(Rank) -> T + Sync) -> Vec<T> {
    let channel = Channel::default();
    let start = |number| {
        let gpu = Gpu::open(number).unwrap();
        let stream = gpu.stream().unwrap();
        rank(Rank {
            number,
            ranks,
            gpu,
            stream,
            round: 0,
            channel: &channel,
        })
    };
    std::thread::scope(|scope| {
        let start = &start;
        let threads: Vec<_> = (0..ranks)
            .map(|number| scope.spawn(move || start(number)))
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    })
}

impl Rank<'_> {
    pub fn exchange(&mut self, mine: &[u8]) -> io::Result<Vec<Vec<u8>>> {
        let round = self.round;
        self.round += 1;
        let mut rounds = self.channel.rounds.lock().unwrap();
        if rounds.len() <= round {
            rounds.push(vec![None; self.ranks]);
        }
        rounds[round][self.number] = Some(mine.to_vec());
        self.channel.given.notify_all();
        let missing = |rounds: &mut Vec<Vec<Option<Vec<u8>>>>| rounds[round].contains(&None);
        let patience = Duration::from_secs(15);
        let (rounds, late) = self
            .channel
            .given
            .wait_timeout_while(rounds, patience, missing)
            .unwrap();
        if late.timed_out() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(rounds[round].iter().flatten().cloned().collect())
    }

    /// Waits for every rank to come here.
    pub fn meet(&mut self) {
        self.exchange(b"here").unwrap();
    }

    /// The communicators among each of `groups`, where this rank is in it.
    pub fn join(&mut self, groups: &[&[usize]]) -> Vec<Option<Communicator>> {
        let mine: Vec<u8> = (groups.iter())
            .flat_map(|ranks| match ranks[0] == self.number {
                true => CommunicatorId::new().unwrap().to_bytes(),
                false => [0; CommunicatorId::BYTES],
            })
            .collect();
        let ids = self.exchange(&mine).unwrap();
        let join = |(i, ranks): (usize, &&[usize])| {
            let id = CommunicatorId::from_bytes(&ids[ranks[0]].as_chunks().0[i]);
            let member = ranks.contains(&self.number);
            member.then(|| self.gpu.join(&id, ranks, self.number).unwrap())
        };
        groups.iter().enumerate().map(join).collect()
    }

    pub fn world(&mut self) -> Communicator {
        let ranks: Vec<usize> = (0..self.ranks).collect();
        self.join(&[&ranks]).remove(0).unwrap()
    }

    pub fn compile(&mut self, step: Step) -> Result<Graph, RuntimeError> {
        let (gpu, mut stream) = (self.gpu.clone(), self.gpu.stream().unwrap());
        let graph = gpu.compile_among(&mut stream, step, |mine| self.exchange(mine));
        // Its workspace is ready for work on any stream.
        stream.synchronize().unwrap();
        graph
    }

    pub fn replay(&mut self, graph: &mut Graph) {
        self.stream.replay(graph).unwrap();
        self.stream.synchronize().unwrap();
    }

    /// `U32` words.
    pub fn words(&mut self, words: &[u32]) -> Tensor {
        let dims = [words.len() as u64];
        self.gpu
            .from_host(&mut self.stream, BufferDType::U32, &dims, words)
            .unwrap()
    }

    pub fn read(&mut self, tensor: &Tensor) -> Vec<u32> {
        tensor.to_host(&mut self.stream).unwrap()
    }
}

