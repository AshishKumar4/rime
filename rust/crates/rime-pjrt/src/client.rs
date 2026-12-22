//! A PJRT client: devices, buffers on them, and programs compiled to run there.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::compile::{Compiled, Target, compile};
use crate::options::Options;
use crate::program::{Program, Shape};
use crate::{Element, Error};

/// What runs compiled programs.
pub trait Backend: Send + Sync {
    /// The name frontends select it by.
    fn name(&self) -> &str;
    /// What runs there, for people.
    fn version(&self) -> &str;
    /// What to compile for. Its devices are this backend's, and each has one memory.
    fn target(&self) -> &Target;
    /// What kind of device `device` is.
    fn kind(&self, device: i64) -> &str;
    /// `bytes` bytes on `device`, holding anything.
    fn allocate(&self, device: i64, bytes: usize) -> Result<Arc<dyn Memory>, Error>;
    /// Makes `compiled` ready to run on `device`.
    fn load(&self, compiled: Arc<Compiled>, device: i64) -> Result<Arc<dyn Loaded>, Error>;
}

/// Bytes on a device. Whoever writes to them sees to it that nothing else uses them.
pub trait Memory: Send + Sync {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Replaces all of them once all work on them so far is done.
    fn write(&self, bytes: &[u8]) -> Result<(), Error>;

    /// Reads the bytes from `at` on. What writes them is done.
    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error>;

    /// Itself, for the backend that made it.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// A program on a device.
pub trait Loaded: Send + Sync {
    /// Starts the program on memory for each of its arguments and results. An argument whose memory a result takes
    /// over has the same as that result. Arguments may still be computed: they are there when all of `after` is over.
    /// The event returned is over when all results are written.
    fn run(&self, inputs: &[Arc<dyn Memory>], outputs: &[Arc<dyn Memory>], after: &[Event]) -> Result<Event, Error>;

    /// Bytes of machine code it is.
    fn code_bytes(&self) -> usize;
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Something that will be over, well or not.
#[derive(Clone, Default)]
pub struct Event(Arc<Pending>);

type Callback = Box<dyn FnOnce(Result<(), Error>) + Send>;

#[derive(Default)]
struct Pending {
    state: Mutex<State>,
    over: Condvar,
}

#[derive(Default)]
struct State {
    outcome: Option<Result<(), Error>>,
    callbacks: Vec<Callback>,
}

impl Event {
    /// One that is over already.
    pub fn over(outcome: Result<(), Error>) -> Self {
        let event = Self::default();
        event.set(outcome);
        event
    }

    /// Ends it and calls everyone who asked to be. Whether it was not over before.
    pub fn set(&self, outcome: Result<(), Error>) -> bool {
        let mut state = lock(&self.0.state);
        if state.outcome.is_some() {
            return false;
        }
        state.outcome = Some(outcome.clone());
        let callbacks = std::mem::take(&mut state.callbacks);
        drop(state);
        self.0.over.notify_all();
        callbacks.into_iter().for_each(|callback| callback(outcome.clone()));
        true
    }

    /// How it ended, if it did.
    pub fn outcome(&self) -> Option<Result<(), Error>> {
        lock(&self.0.state).outcome.clone()
    }

    pub fn wait(&self) -> Result<(), Error> {
        let mut state = lock(&self.0.state);
        loop {
            if let Some(outcome) = &state.outcome {
                return outcome.clone();
            }
            state = self.0.over.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Calls `callback` when it is over, or now.
    pub fn on_over(&self, callback: impl FnOnce(Result<(), Error>) + Send + 'static) {
        let mut state = lock(&self.0.state);
        match state.outcome.clone() {
            Some(outcome) => {
                drop(state);
                callback(outcome);
            }
            None => state.callbacks.push(Box::new(callback)),
        }
    }
}

/// A backend and what frontends do with it.
pub struct Client {
    backend: Box<dyn Backend>,
}

impl Client {
    pub fn new(backend: Box<dyn Backend>) -> Self {
        Self { backend }
    }

    pub fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    pub fn devices(&self) -> &[i64] {
        &self.backend.target().devices
    }

    /// Compiles a module, in MLIR bytecode or generic text, with a serialized `CompileOptionsProto`.
    pub fn compile(&self, code: &[u8], options: &[u8]) -> Result<Executable, Error> {
        let options = Options::read(options)?;
        let compiled = Arc::new(compile(Program::read(code)?, &options, self.backend.target())?);
        let first = options.devices.first().or(self.devices().first()).copied();
        let device = first.ok_or_else(|| Error::precondition("there is no device to run on"))?;
        let loaded = self.backend.load(Arc::clone(&compiled), device)?;
        Ok(Executable { compiled, device, code: code.to_vec(), loaded: Mutex::new(Some(loaded)) })
    }

    /// A tensor on `device` with these elements, in row-major order.
    pub fn buffer(&self, device: i64, shape: Shape, bytes: &[u8]) -> Result<Buffer, Error> {
        if bytes.len() != shape.bytes() {
            let (given, wanted) = (bytes.len(), shape.bytes());
            return Err(Error::invalid(format!("{given} bytes are given for a tensor of {wanted}")));
        }
        let memory = self.backend.allocate(device, bytes.len())?;
        memory.write(bytes)?;
        Ok(Buffer::new(shape, device, memory, Event::over(Ok(()))))
    }
}

/// A tensor on a device.
pub struct Buffer {
    shape: Shape,
    device: i64,
    /// `None` once it was deleted, or a program took it over.
    memory: Mutex<Option<Arc<dyn Memory>>>,
    ready: Event,
}

impl Buffer {
    fn new(shape: Shape, device: i64, memory: Arc<dyn Memory>, ready: Event) -> Self {
        Self { shape, device, memory: Mutex::new(Some(memory)), ready }
    }

    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    pub const fn device(&self) -> i64 {
        self.device
    }

    /// Over when it holds its elements.
    pub const fn ready(&self) -> &Event {
        &self.ready
    }

    pub fn delete(&self) {
        lock(&self.memory).take();
    }

    pub fn is_deleted(&self) -> bool {
        lock(&self.memory).is_none()
    }

    fn memory(&self) -> Result<Arc<dyn Memory>, Error> {
        let memory = lock(&self.memory).clone();
        memory.ok_or_else(|| Error::precondition("the buffer was deleted, or a program took it over"))
    }

    /// Reads its bytes from `at` on, in row-major order.
    pub fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let memory = self.memory()?;
        if at.checked_add(into.len()).is_none_or(|end| end > memory.len()) {
            let (len, all) = (into.len(), memory.len());
            return Err(Error::invalid(format!("{len} bytes from byte {at} of a buffer of {all}")));
        }
        self.ready.wait()?;
        memory.read(at, into)
    }

    /// Another tensor with the same elements on `device`.
    pub fn copy_to(&self, client: &Client, device: i64) -> Result<Self, Error> {
        let mut bytes = crate::eval::zeroed(self.shape.bytes())?;
        self.read(0, &mut bytes)?;
        client.buffer(device, self.shape.clone(), &bytes)
    }
}

/// A program compiled for a device.
pub struct Executable {
    compiled: Arc<Compiled>,
    device: i64,
    /// What it was compiled from.
    code: Vec<u8>,
    /// `None` once it was deleted.
    loaded: Mutex<Option<Arc<dyn Loaded>>>,
}

impl Executable {
    pub fn compiled(&self) -> &Compiled {
        &self.compiled
    }

    pub const fn device(&self) -> i64 {
        self.device
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }

    pub fn delete(&self) {
        lock(&self.loaded).take();
    }

    pub fn is_deleted(&self) -> bool {
        lock(&self.loaded).is_none()
    }

    pub fn code_bytes(&self) -> usize {
        lock(&self.loaded).as_ref().map_or(0, |loaded| loaded.code_bytes())
    }

    /// The shapes of its results.
    pub fn outputs(&self) -> impl ExactSizeIterator<Item = &Shape> {
        self.compiled.outputs.iter().map(|tensor| &self.compiled.tensors[*tensor].shape)
    }

    /// Runs it on `args`. An argument whose memory a result takes over is gone after that, unless its place is in
    /// `keep`.
    pub fn execute(&self, client: &Client, args: &[&Buffer], keep: &[i64]) -> Result<(Vec<Buffer>, Event), Error> {
        let loaded = lock(&self.loaded).clone();
        let loaded = loaded.ok_or_else(|| Error::precondition("the program was deleted"))?;
        let Compiled { tensors, inputs, aliases, .. } = &*self.compiled;
        if args.len() != inputs.len() {
            let (given, taken) = (args.len(), inputs.len());
            return Err(Error::invalid(format!("{given} arguments are given to a program that takes {taken}")));
        }
        let mut memory = Vec::with_capacity(args.len());
        for (nth, (arg, input)) in args.iter().zip(inputs).enumerate() {
            let wanted = &tensors[*input].shape;
            if arg.shape != *wanted || arg.device != self.device {
                let Shape { element, dims } = &arg.shape;
                return Err(Error::invalid(format!(
                    "argument {nth} is {dims:?} {element} on device {}, and the program takes {:?} {} on device {}",
                    arg.device, wanted.dims, wanted.element, self.device
                )));
            }
            memory.push(arg.memory()?);
        }
        let mut outputs: Vec<Option<Arc<dyn Memory>>> = vec![None; self.compiled.outputs.len()];
        let mut taken = Vec::new();
        for (nth, result) in aliases.iter().enumerate().filter_map(|(nth, alias)| Some((nth, (*alias)?))) {
            if keep.contains(&(nth as i64)) {
                args[nth].ready.wait()?;
                let mut bytes = crate::eval::zeroed(memory[nth].len())?;
                memory[nth].read(0, &mut bytes)?;
                memory[nth] = client.backend.allocate(self.device, bytes.len())?;
                memory[nth].write(&bytes)?;
            } else {
                taken.push(nth);
            }
            outputs[result] = Some(Arc::clone(&memory[nth]));
        }
        let twice = |nth: &usize| (0..args.len()).any(|other| other != *nth && std::ptr::eq(args[other], args[*nth]));
        if let Some(nth) = taken.iter().copied().find(twice) {
            return Err(Error::invalid(format!("argument {nth} is taken over by a result and given twice")));
        }
        let mut results = Vec::with_capacity(outputs.len());
        for (memory, shape) in outputs.into_iter().zip(self.outputs()) {
            results.push(memory.map_or_else(|| client.backend.allocate(self.device, shape.bytes()), Ok)?);
        }
        let after: Vec<Event> =
            args.iter().map(|arg| &arg.ready).filter(|ready| ready.outcome().is_none_or(|over| over.is_err())).cloned().collect();
        let ready = loaded.run(&memory, &results, &after)?;
        taken.into_iter().for_each(|nth| args[nth].delete());
        let results = results.into_iter().zip(self.outputs());
        let results = results.map(|(memory, shape)| Buffer::new(shape.clone(), self.device, memory, ready.clone()));
        Ok((results.collect(), ready))
    }
}

/// Copies a tensor between row-major order and any other: `strides` are the bytes from each element to the next along
/// each dimension, from the one at `start`. Calls `copy` with where each run of `count` bytes is in the first and
/// in the second.
pub(crate) fn strided(
    (element, dims): (Element, &[u64]),
    strides: &[i64],
    mut copy: impl FnMut(usize, isize, usize),
) -> Result<(), Error> {
    if strides.len() != dims.len() {
        return Err(Error::invalid(format!("{} strides for {} dimensions", strides.len(), dims.len())));
    }
    if dims.contains(&0) {
        return Ok(());
    }
    // The inner dimensions that are laid out as here are one run.
    let mut run = element.bytes();
    let mut outer = dims.len();
    while outer > 0 && (strides[outer - 1] == run as i64 || dims[outer - 1] == 1) {
        outer -= 1;
        run *= dims[outer] as usize;
    }
    let mut index = vec![0; outer];
    let mut at = 0;
    loop {
        let there: i64 = index.iter().zip(strides).map(|(at, stride): (&u64, _)| *at as i64 * stride).sum();
        copy(at, there as isize, run);
        at += run;
        let Some(dim) = (0..outer).rev().find(|dim| index[*dim] + 1 < dims[*dim]) else {
            return Ok(());
        };
        index[dim] += 1;
        index[dim + 1..].fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Host;
    use crate::number::Number;

    fn client() -> Client {
        Client::new(Box::new(Host::new(2)))
    }

    fn floats(client: &Client, dims: &[u64], values: &[f32]) -> Buffer {
        let bytes: Vec<u8> = values.iter().flat_map(|val| val.to_le_bytes()).collect();
        let shape = Shape { element: Element::F32, dims: dims.to_vec() };
        client.buffer(client.devices()[0], shape, &bytes).expect("a buffer")
    }

    fn numbers(buffer: &Buffer) -> Vec<f64> {
        let mut bytes = vec![0; buffer.shape().bytes()];
        buffer.read(0, &mut bytes).expect("its bytes");
        let element = buffer.shape().element;
        bytes.chunks_exact(element.bytes()).map(|bytes| Number::read(element, bytes).float()).collect()
    }

    fn compiled(client: &Client, name: &str) -> Executable {
        client.compile(&crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc")), &[]).expect(name)
    }

    #[test]
    fn exported_programs_compute_what_they_say() {
        let client = client();
        let run = |name: &str, args: &[&Buffer]| -> Vec<Vec<f64>> {
            let (results, done) = compiled(&client, name).execute(&client, args, &[]).expect(name);
            done.wait().expect(name);
            results.iter().map(numbers).collect()
        };
        assert_eq!(run("add_one", &[&floats(&client, &[3], &[1.0, 2.5, -1.0])]), [[2.0, 3.5, 0.0]]);

        let x: Vec<f32> = (0..20).map(|i| (i as f32 * 7.0) % 11.0 - 5.0).collect();
        let start = client.buffer(0, Shape { element: Element::S32, dims: vec![] }, &1i32.to_le_bytes()).expect("one");
        let found = run("shapes", &[&floats(&client, &[4, 5], &x), &start]);
        // Rows 1 and 2, columns 0 to 2, twice, the second time upside down; padded, turned, and every third taken.
        let slice = [[x[5], x[6], x[7]], [x[10], x[11], x[12]]];
        let rows = [slice[0], slice[1], slice[1], slice[0]];
        let padded = |row: usize, column: usize| if row == 0 || column > 2 { 7.0 } else { rows[row - 1][column] };
        let flat: Vec<f32> = (0..25).map(|i| padded(i % 5, i / 5)).collect();
        let every_third: Vec<f64> = (1..20).step_by(3).map(|i| flat[i].into()).collect();
        assert_eq!(found[0], every_third);
        let largest = |row: &[f32]| (0..5).fold(0, |best, i| if row[i] > row[best] { i } else { best }) as f64;
        assert_eq!(found[1], x.chunks(5).map(largest).collect::<Vec<_>>());
        assert_eq!(found[2], x.iter().map(|val| f64::from(val.abs().trunc())).collect::<Vec<_>>());
        let updated = |i: usize| if i / 5 < 2 && (1..4).contains(&(i % 5)) { slice[i / 5][i % 5 - 1] } else { x[i] };
        assert_eq!(found[3], (0..20).map(|i| updated(i).into()).collect::<Vec<f64>>());

        let three = client.buffer(0, Shape { element: Element::S32, dims: vec![] }, &3i32.to_le_bytes()).expect("three");
        assert_eq!(run("loop", &[&three]), [[(0..5).fold(3, |c, i| c * 2 + i).into()]]);
        assert_eq!(
            run("consts", &[&floats(&client, &[2, 2], &[1.0; 4])]),
            [vec![f64::INFINITY; 4], vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]
        );
    }

    /// `loss_grad` returns a loss and its gradient, which has to be how the loss changes.
    #[test]
    fn a_gradient_is_that_of_its_loss() {
        let client = client();
        let program = compiled(&client, "loss_grad");
        let values = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|i| ((i * 37 % 17) as f32 - 8.0) * scale).collect() };
        let (w, x, y) = (values(12, 0.05), values(20, 0.1), values(15, 0.02));
        let run = |w: &[f32]| -> Vec<Vec<f64>> {
            let args = [&floats(&client, &[4, 3], w), &floats(&client, &[5, 4], &x), &floats(&client, &[5, 3], &y)];
            program.execute(&client, &args, &[]).expect("a result").0.iter().map(numbers).collect()
        };
        let gradient = &run(&w)[1];
        for i in 0..w.len() {
            let moved = |by: f32| {
                let mut w = w.clone();
                w[i] += by;
                run(&w)[0][0]
            };
            let slope = (moved(0.01) - moved(-0.01)) / 0.02;
            assert!((slope - gradient[i]).abs() < 1e-4, "{i}: {slope} is not {}", gradient[i]);
        }
    }

    /// A module whose main maps `%a`, which its first result may take over, to `results`.
    fn taking_over(body: &str, results: &str, count: usize) -> String {
        let ty = "tensor<4xf32>";
        let types = vec![ty; count].join(", ");
        format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> ({types}),
                                  arg_attrs = [{{tf.aliasing_output = 0 : i32}}]}}> ({{
                 ^bb0(%a: {ty}):
                 {body}
                 \"func.return\"({results}) : ({types}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        )
    }

    #[test]
    fn a_result_takes_over_its_argument_only_where_that_is_right() {
        let client = client();
        let negate = |from: &str, to: &str| {
            format!("{to} = \"stablehlo.negate\"({from}) : (tensor<4xf32>) -> tensor<4xf32>\n")
        };
        let first = [1.0f32, 2.0, 3.0, 4.0];
        let minus: Vec<f64> = first.iter().map(|val| -f64::from(*val)).collect();
        let plus: Vec<f64> = first.iter().map(|val| f64::from(*val)).collect();
        // The argument is read only before the result is written; read by the same operation; read after it; returned.
        let cases = [
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r"), "%r", vec![&minus], true),
            (negate("%a", "%r"), "%r", vec![&minus], false),
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r") + &negate("%a", "%s"), "%r, %s",
                vec![&minus, &minus], false),
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r"), "%r, %a", vec![&minus, &plus], false),
        ];
        for (body, results, want, shares) in cases {
            let program = client.compile(taking_over(&body, results, want.len()).as_bytes(), &[]).expect(&body);
            assert_eq!(program.compiled().aliases, [shares.then_some(0)], "{body}");
            for keep in [&[][..], &[0]] {
                let arg = floats(&client, &[4], &first);
                let (found, _) = program.execute(&client, &[&arg], keep).expect(&body);
                assert_eq!(found.iter().map(numbers).collect::<Vec<_>>().iter().collect::<Vec<_>>(), want, "{body}");
                assert_eq!(arg.is_deleted(), shares && keep.is_empty());
                if !arg.is_deleted() {
                    assert_eq!(numbers(&arg), plus);
                }
            }
        }
    }

    /// What a call returns may be what a call in it returns, its own argument, or a constant.
    #[test]
    fn calls_return_what_they_were_given_or_got() {
        let client = client();
        let ty = "tensor<2xf32>";
        let function = |name: &str, results: usize, body: &str| {
            let types = vec![ty; results].join(", ");
            format!(
                "\"func.func\"() <{{sym_name = \"{name}\", function_type = ({ty}) -> ({types})}}> ({{
                   ^bb0(%a: {ty}):
                   {body} : ({types}) -> ()
                 }}) : () -> ()\n"
            )
        };
        let call = |name: &str| format!("\"func.call\"(%a) <{{callee = @{name}}}> : ({ty}) -> ({ty}, {ty}, {ty})\n");
        let inner = format!(
            "%n = \"stablehlo.negate\"(%a) : ({ty}) -> {ty}
             %c = \"stablehlo.constant\"() <{{value = dense<7.0> : {ty}}}> : () -> {ty}
             \"func.return\"(%n, %a, %c)"
        );
        let outer = format!("%r:3 = {} \"func.return\"(%r#0, %r#1, %r#2)", call("inner"));
        let main = format!("%r:3 = {} \"func.return\"(%r#2, %r#0, %r#1, %r#0)", call("outer"));
        let functions = function("main", 4, &main) + &function("outer", 3, &outer) + &function("inner", 3, &inner);
        let module = format!("\"builtin.module\"() ({{ {functions} }}) : () -> ()");
        let program = client.compile(module.as_bytes(), &[]).expect("a program");
        let (found, _) = program.execute(&client, &[&floats(&client, &[2], &[1.0, 2.0])], &[]).expect("results");
        let found: Vec<Vec<f64>> = found.iter().map(numbers).collect();
        assert_eq!(found, [[7.0, 7.0], [-1.0, -2.0], [1.0, 2.0], [-1.0, -2.0]]);
    }

    #[test]
    fn what_cannot_run_says_why() {
        let client = client();
        let refused = |name: &str| {
            let code = crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc"));
            client.compile(&code, &[]).err().expect(name)
        };
        assert_eq!(refused("sharded").code, crate::Code::Unimplemented);
        let program = compiled(&client, "add_one");
        let good = floats(&client, &[3], &[0.0; 3]);
        assert!(program.execute(&client, &[], &[]).is_err());
        assert!(program.execute(&client, &[&floats(&client, &[4], &[0.0; 4])], &[]).is_err());
        let elsewhere = good.copy_to(&client, client.devices()[1]).expect("a copy");
        assert!(program.execute(&client, &[&elsewhere], &[]).is_err());
        good.delete();
        assert_eq!(program.execute(&client, &[&good], &[]).err().expect("an error").code, crate::Code::FailedPrecondition);
        program.delete();
        assert!(program.execute(&client, &[&elsewhere], &[]).is_err());
    }

    #[test]
    fn events_call_back_once_and_wake_whoever_waits() {
        let event = Event::default();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let note = |event: &Event| {
            let calls = Arc::clone(&calls);
            event.on_over(move |outcome| calls.lock().expect("no panic").push(outcome.is_ok()));
        };
        note(&event);
        assert!(event.outcome().is_none());
        let waiting = std::thread::spawn({
            let event = event.clone();
            move || event.wait()
        });
        assert!(event.set(Err(Error::invalid("no"))));
        assert!(!event.set(Ok(())));
        note(&event);
        assert!(waiting.join().expect("no panic").is_err());
        assert_eq!(*calls.lock().expect("no panic"), [false, false]);
    }

    #[test]
    fn strides_say_where_each_element_is() {
        let places = |dims: &[u64], strides: &[i64]| {
            let mut found = Vec::new();
            strided((Element::S16, dims), strides, |at, there, count| found.push((at, there, count))).map(|()| found)
        };
        assert_eq!(places(&[2, 3], &[6, 2]), Ok(vec![(0, 0, 12)]));
        assert_eq!(places(&[2, 3], &[8, 2]), Ok(vec![(0, 0, 6), (6, 8, 6)]));
        assert_eq!(places(&[2, 2], &[2, 4]), Ok(vec![(0, 0, 2), (2, 4, 2), (4, 2, 2), (6, 6, 2)]));
        assert_eq!(places(&[2], &[-2]), Ok(vec![(0, 0, 2), (2, -2, 2)]));
        assert_eq!(places(&[0, 3], &[1, 1]), Ok(vec![]));
        assert_eq!(places(&[], &[]), Ok(vec![(0, 0, 2)]));
        assert!(places(&[2], &[]).is_err());
    }
}
