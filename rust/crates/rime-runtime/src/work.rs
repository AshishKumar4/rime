use std::ffi::c_void;
use std::ptr::{from_mut, null, null_mut};
use std::sync::Arc;

use cuda_core::{
    Context, DriverError, Function, IntoResult, Stream, launch_kernel_ex_on_stream,
    launch_kernel_on_stream, sys,
};
use rime_ffi::tma_encode::RawTensorMap;

use crate::owned::Owned;

/// A kernel's function. Its module is unloaded with the last of these.
pub(crate) type EntryPoint = Owned<Function>;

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
    /// Whether this kernel signals programmatic launch completion (`griddepcontrol.launch_dependents`).
    pub(crate) pdl_producer: bool,
    /// Whether this kernel waits on programmatic dependencies (`griddepcontrol.wait`).
    pub(crate) pdl_consumer: bool,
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

    /// Calls `then` with this as the parameters of a node, reusing `ptrs` for the kernel parameter
    /// pointer table without per-node heap allocations.
    fn with_node_params<T>(
        &mut self,
        ptrs: &mut Vec<*mut c_void>,
        then: impl FnOnce(&mut sys::CUgraphNodeParams) -> T,
    ) -> T {
        ptrs.clear();
        ptrs.extend(self.params.iter_mut().map(Param::pointer));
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
            kernelParams: ptrs.as_mut_ptr(),
            extra: null_mut(),
            kern: null_mut(),
            ctx: null_mut(),
        };
        then(&mut node)
    }

    /// Adds the launch to `graph`, after `waits` (with optional per-edge dependency annotations).
    ///
    /// # Safety
    /// `graph` must be a live graph and `waits` nodes of it, `edges` (when `Some`) must have
    /// length `waits.len()`, the kernel's context must be current, and the memory the parameters
    /// point into must be held whenever the graph runs.
    pub(crate) unsafe fn add_to_with_edges(
        mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        edges: Option<&[sys::CUgraphEdgeData]>,
    ) -> Result<sys::CUgraphNode, DriverError> {
        let cluster = self.cluster;
        let mut ptrs = Vec::with_capacity(self.params.len());
        // SAFETY: the caller's promises; the driver copies the parameters during the call.
        let added = self.with_node_params(&mut ptrs, |node| unsafe {
            add_node_with_edges(graph, waits, edges, node)
        })?;
        if cluster != [1, 1, 1] {
            // SAFETY: every bit pattern is a value of this C union.
            let mut value: sys::CUkernelNodeAttrValue = unsafe { std::mem::zeroed() };
            // SAFETY: `clusterDim`, three `unsigned int`s, is a member of the union and starts it.
            unsafe { from_mut(&mut value).cast::<[u32; 3]>().write(cluster) };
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

    /// Adds the launch to `graph`, after `waits` with ordinary dependency edges.
    ///
    /// # Safety
    /// As for [`add_to_with_edges`](Self::add_to_with_edges).
    #[allow(dead_code)]
    pub(crate) unsafe fn add_to(
        self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
    ) -> Result<sys::CUgraphNode, DriverError> {
        // SAFETY: the caller's promises.
        unsafe { self.add_to_with_edges(graph, waits, None) }
    }

    /// Makes this the launch of `node` when `executable` runs from now on, reusing `ptrs` across
    /// calls. Its cluster stays what it was.
    ///
    /// # Safety
    /// As for [`set_node`], of a node [`add_to`](Self::add_to) made of the same kernel. The memory the parameters
    /// point into must be held whenever the graph runs.
    pub(crate) unsafe fn set_with_scratch(
        &mut self,
        executable: sys::CUgraphExec,
        node: sys::CUgraphNode,
        ptrs: &mut Vec<*mut c_void>,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller's promises; the driver copies the parameters during the call.
        self.with_node_params(ptrs, |params| unsafe { set_node(executable, node, params) })
    }
}

/// Fills `bytes` bytes at `address`, using 32-bit or 16-bit graph memset widths when aligned.
pub(crate) fn fill_node(
    context: &Context,
    address: u64,
    byte: u8,
    bytes: u64,
) -> sys::CUgraphNodeParams {
    let (element_size, width, value) = crate::runtime_abi::plan_fill_params(address, byte, bytes)
        .expect("fill span fits in usize");
    let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMSET);
    node.__bindgen_anon_1.memset = sys::CUDA_MEMSET_NODE_PARAMS_v2 {
        dst: address,
        pitch: 0,
        value,
        elementSize: element_size,
        width,
        height: 1,
        ctx: context.cu_ctx(),
    };
    node
}

/// Copies `bytes` bytes on the device.
pub(crate) fn copy_node(
    context: &Context,
    from: u64,
    to: u64,
    bytes: u64,
) -> sys::CUgraphNodeParams {
    let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY);
    let mut params = sys::CUDA_MEMCPY_NODE_PARAMS {
        copyCtx: context.cu_ctx(),
        // SAFETY: a C struct of integers and pointers, all of which may be zero.
        ..unsafe { std::mem::zeroed() }
    };
    params.copyParams.srcMemoryType = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
    params.copyParams.srcDevice = from;
    params.copyParams.dstMemoryType = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
    params.copyParams.dstDevice = to;
    params.copyParams.WidthInBytes = bytes as usize;
    params.copyParams.Height = 1;
    params.copyParams.Depth = 1;
    node.__bindgen_anon_1.memcpy = params;
    node
}

/// Gives `node` new parameters for when `executable` runs from now on. Of runs already on a stream, cuda.h says:
/// "The modifications only affect future launches of hGraphExec. Already enqueued or running launches of
/// hGraphExec are not affected by this call."
///
/// Of a node in the body of a loop, cuda.h does not say that this may be done: only that the node is one "from the
/// graph from which graphExec was instantiated", and that `cuGraphExecUpdate` changes such nodes. XLA does it, with the
/// executable of the outermost graph (`CudaCommandBuffer::graph_exec` in its `cuda_command_buffer.cc`), and
/// `tests/numerics.rs` checks it on a device.
///
/// # Safety
/// `executable` must have been made of a live graph that `node` is of, in a loop or not, and no other thread may use
/// either meanwhile. The graph's context must be current. `params` must be valid parameters of the node's type,
/// which differ from what it was made with only in addresses of the same context, or for a kernel in anything but
/// the kernel.
pub(crate) unsafe fn set_node(
    executable: sys::CUgraphExec,
    node: sys::CUgraphNode,
    params: &mut sys::CUgraphNodeParams,
) -> Result<(), DriverError> {
    // SAFETY: the caller's promises.
    unsafe { sys::cuGraphExecNodeSetParams(executable, node, params) }.result()
}

/// The parameters of a node of type `kind`, with every byte that is not then set at zero, as CUDA asks.
pub(crate) fn zeroed_node(kind: sys::CUgraphNodeType) -> sys::CUgraphNodeParams {
    // SAFETY: a C struct of integers, pointers and unions of them, all of which may be zero.
    let mut node: sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    node.type_ = kind;
    node
}

/// Ordinary full-serialization CUDA graph edge annotation.
pub(crate) fn default_edge() -> sys::CUgraphEdgeData {
    // SAFETY: zero-initialized `CUgraphEdgeData` denotes `CU_GRAPH_DEPENDENCY_TYPE_DEFAULT`.
    unsafe { std::mem::zeroed() }
}

/// Programmatic Dependent Launch (`PDL`) CUDA graph edge annotation
/// (`CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC` + `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`), allowing
/// a downstream `griddepcontrol.wait` kernel on sm_90+ to overlap prologue setup with an upstream
/// `griddepcontrol.launch_dependents` kernel's epilogue.
pub(crate) fn programmatic_edge() -> sys::CUgraphEdgeData {
    let mut edge = default_edge();
    edge.from_port = 1; // CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
    edge.to_port = 0;
    edge.type_ = sys::CUgraphDependencyType_enum_CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8;
    edge
}

/// Adds a node to `graph` after `waits`, with optional per-edge dependency annotations.
///
/// # Safety
/// `graph` must be a live graph, `waits` nodes of it with none twice, `edges` (when `Some`) must
/// have `edges.len() == waits.len()`, and `node` must be valid parameters of its type.
pub(crate) unsafe fn add_node_with_edges(
    graph: sys::CUgraph,
    waits: &[sys::CUgraphNode],
    edges: Option<&[sys::CUgraphEdgeData]>,
    node: &mut sys::CUgraphNodeParams,
) -> Result<sys::CUgraphNode, DriverError> {
    assert!(crate::runtime_abi::validate_pdl_edge_slice(
        waits.len(),
        edges.map(<[_]>::len),
    ));
    let mut added = null_mut();
    let edge_ptr = match edges {
        Some(slice) => slice.as_ptr(),
        None => null(),
    };
    // SAFETY: the caller's promises.
    unsafe { sys::cuGraphAddNode_v2(&mut added, graph, waits.as_ptr(), edge_ptr, waits.len(), node) }
        .result()?;
    Ok(added)
}

/// Adds a node to `graph` after `waits` with ordinary dependency edges.
///
/// # Safety
/// `graph` must be a live graph, `waits` nodes of it with none twice, and `node` valid parameters of its
/// type.
pub(crate) unsafe fn add_node(
    graph: sys::CUgraph,
    waits: &[sys::CUgraphNode],
    node: &mut sys::CUgraphNodeParams,
) -> Result<sys::CUgraphNode, DriverError> {
    // SAFETY: the caller's promises.
    unsafe { add_node_with_edges(graph, waits, None, node) }
}
