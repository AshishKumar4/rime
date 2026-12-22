use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr::{from_mut, null, null_mut};
use std::sync::Arc;

use cuda_core::{
    DriverError, Function, IntoResult, Stream, launch_kernel_ex_on_stream, launch_kernel_on_stream,
    sys,
};
use rime_ffi::tma_encode::RawTensorMap;

/// A kernel's function, whose module is unloaded with the last of its functions.
#[derive(Debug)]
pub(crate) struct EntryPoint(ManuallyDrop<Function>);

impl EntryPoint {
    pub(crate) fn new(function: Function) -> Arc<Self> {
        Arc::new(Self(ManuallyDrop::new(function)))
    }
}

impl Deref for EntryPoint {
    type Target = Function;

    fn deref(&self) -> &Function {
        &self.0
    }
}

impl Drop for EntryPoint {
    fn drop(&mut self) {
        // To unload its module, cuda-core makes the context current, which takes any error the context has
        // yet to report, and drops it. This puts it back.
        let context = self.0.context().clone();
        let unreported = context.check_err();
        // SAFETY: nothing uses the function after this.
        unsafe { ManuallyDrop::drop(&mut self.0) };
        context.record_err(unreported);
    }
}

/// A kernel with its launch shape and parameters, ready to put on a stream or in a graph.
///
/// Whoever makes one promises that the parameters are what the kernel takes, and that the shape is one
/// it is written for. Whoever runs it holds the memory its parameters point into until it is done.
#[derive(Clone, Debug)]
pub(crate) struct Work {
    pub(crate) function: Arc<EntryPoint>,
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) cluster: [u32; 3],
    pub(crate) smem_bytes: u32,
    pub(crate) params: Vec<Param>,
}

#[derive(Clone)]
pub(crate) enum Param {
    U32(u32),
    U64(u64),
    TensorMap(Box<RawTensorMap>),
}

impl std::fmt::Debug for Param {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::U32(value) => write!(f, "{value:#x}u32"),
            Self::U64(value) => write!(f, "{value:#x}u64"),
            Self::TensorMap(_) => f.write_str("tensor map"),
        }
    }
}

impl Param {
    fn pointer(&mut self) -> *mut c_void {
        match self {
            Self::U32(value) => from_mut(value).cast(),
            Self::U64(value) => from_mut(value).cast(),
            Self::TensorMap(map) => from_mut(map.as_mut()).cast(),
        }
    }
}

impl Work {
    fn pointers(&mut self) -> Vec<*mut c_void> {
        self.params.iter_mut().map(Param::pointer).collect()
    }

    /// # Safety
    /// `stream` must be of the kernel's context, and the memory the parameters point into must be held
    /// until the launch is done.
    pub(crate) unsafe fn launch(mut self, stream: &Stream) -> Result<(), DriverError> {
        let (grid, block, cluster) = (self.grid.into(), self.block.into(), self.cluster);
        let mut params = self.pointers();
        // SAFETY: the driver copies the parameters during the call; the rest is this type's promise and
        // the caller's.
        unsafe {
            if cluster == [1, 1, 1] {
                launch_kernel_on_stream(
                    &self.function,
                    grid,
                    block,
                    self.smem_bytes,
                    stream,
                    &mut params,
                )
            } else {
                launch_kernel_ex_on_stream(
                    &self.function,
                    grid,
                    block,
                    self.smem_bytes,
                    cluster.into(),
                    stream,
                    &mut params,
                )
            }
        }
    }

    /// Adds the launch to `graph`, after `waits`.
    ///
    /// # Safety
    /// `graph` must be a live graph and `waits` nodes of it, the kernel's context must be current, and
    /// the memory the parameters point into must be held whenever the graph runs.
    pub(crate) unsafe fn add_to(
        mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
    ) -> Result<sys::CUgraphNode, DriverError> {
        let mut params = self.pointers();
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL);
        node.__bindgen_anon_1.kernel = sys::CUDA_KERNEL_NODE_PARAMS_v3 {
            // SAFETY: `self` holds the function, whose handle the driver only reads in this call; the
            // graph's owner holds it from there.
            func: unsafe { self.function.cu_function() },
            gridDimX: self.grid[0],
            gridDimY: self.grid[1],
            gridDimZ: self.grid[2],
            blockDimX: self.block[0],
            blockDimY: self.block[1],
            blockDimZ: self.block[2],
            sharedMemBytes: self.smem_bytes,
            kernelParams: params.as_mut_ptr(),
            extra: null_mut(),
            kern: null_mut(),
            ctx: null_mut(),
        };
        // SAFETY: the caller's promises; the driver copies the parameters during the call.
        let added = unsafe { add_node(graph, waits, &mut node) }?;
        if self.cluster != [1, 1, 1] {
            // SAFETY: every bit pattern is a value of this C union.
            let mut value: sys::CUkernelNodeAttrValue = unsafe { std::mem::zeroed() };
            // SAFETY: `clusterDim`, three `unsigned int`s, is a member of the union and starts it.
            unsafe { from_mut(&mut value).cast::<[u32; 3]>().write(self.cluster) };
            // SAFETY: `added` is a live kernel node, and `value` is what this attribute takes.
            unsafe {
                sys::cuGraphKernelNodeSetAttribute(
                    added,
                    sys::CUlaunchAttributeID_enum_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    &value,
                )
            }
            .result()?;
        }
        Ok(added)
    }
}

/// The parameters of a node of type `kind`, with every byte that is not then set at zero, as CUDA asks.
pub(crate) fn zeroed_node(kind: sys::CUgraphNodeType) -> sys::CUgraphNodeParams {
    // SAFETY: a C struct of integers, pointers and unions of them, all of which may be zero.
    let mut node: sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    node.type_ = kind;
    node
}

/// Adds a node to `graph` after `waits`.
///
/// # Safety
/// `graph` must be a live graph, `waits` nodes of it with none twice, and `node` valid parameters of its
/// type.
pub(crate) unsafe fn add_node(
    graph: sys::CUgraph,
    waits: &[sys::CUgraphNode],
    node: &mut sys::CUgraphNodeParams,
) -> Result<sys::CUgraphNode, DriverError> {
    let mut added = null_mut();
    // SAFETY: the caller's promises. No edge data means ordinary waits.
    unsafe { sys::cuGraphAddNode_v2(&mut added, graph, waits.as_ptr(), null(), waits.len(), node) }
        .result()?;
    Ok(added)
}
