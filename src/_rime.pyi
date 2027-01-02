"""Static type stubs for Rime (`_rime`), Dew's native Rust PyO3 compiler core."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, Generic, Literal, NotRequired, Protocol, TypedDict, TypeVar, overload

CANON_VERSION: int
REGION_IR_VERSION: int
BUNDLE_SCHEMA_VERSION: int
LAUNCH_ABI_VERSION: int
RIME_CORE_VERSION: str
RIME_SOURCE_DIGEST: str
RIME_ALGEBRA_SOURCE_DIGEST: str
CUDA_TARGET_NAME: str
CPU_ABI_TARGET_NAME: str
CUDA_MAX_GRID_X: int
CUDA_MAX_GRID_Y: int
CUDA_MAX_GRID_Z: int
RECURRENCE_CHUNK: int
CHUNK_TABLE_WORDS: int
CANON_NODE_KINDS: dict[str, int]

class CanonNodeKinds:
    NULL: int
    BOOL: int
    INT: int
    FLOAT_BITS: int
    COMPLEX_BITS: int
    STR: int
    BYTES: int
    DTYPE: int
    SCALAR_ARRAY: int
    ND_ARRAY: int
    JAX_ARRAY: int
    SEQUENCE: int
    SET: int
    MAP: int
    MAP_ENTRY: int
    RECORD: int
    NAMED_FIELD: int
    NAMED: int
    CLASS: int
    OWN: int
    CLASS_DEF: int
    GENERATED_FIELD: int
    FUNCTION: int
    FUNCTION_READS: int
    MODULE: int
    LOGGER: int
    PARTIAL: int
    METHOD: int
    JIT: int
    OUTER_PROGRAM: int
    NATIVE: int
    STATELESS: int
    MADE_CLASS: int
    OBJECT: int
    FORMAT: int
    LAYOUT_AUTO: int
    DEVICE: int
    DEVICE_SHARDING: int
    TRACEBACK: int
    TREE_NODE: int
    TREE_LEAF: int
    TREE_NONE: int
    CONVERTER: int
    LIBRARY_SENTINEL: int
    CUSTOM_RULE: int
    KNOWN_OVERRIDE: int
    MISSING: int
    UNSPECIFIED: int
    UNORDERED_SET: int
    UNORDERED_MAP: int
    ENUM_VALUE: int
    LAYOUT: int
    MESH: int
    ABSTRACT_MESH: int
    NAMED_SHARDING: int
    PARTITION_SPEC: int
    SHAPED_ARRAY: int
    JAXPR: int
    JAXPR_VAR: int
    JAXPR_EQN: int
    JAXPR_LITERAL: int
    PRIMITIVE: int
    EQN_CONTEXT: int
    EFFECT: int
    HI_PRIMITIVE: int
    OPAQUE_REF: int

NODE_KINDS: CanonNodeKinds
CUDA_EXPONENTIALS: float
INTEGER_PER_CLOCK: float
SHARED_BUDGET: int
SUMMED_UNITS: list[str]
ISSUED_UNITS: list[str]
RESIDUAL_FEATURE_NAMES: list[str]

class PtxasProbe(TypedDict):
    version: tuple[int, int, int]
    build_id: str
    binary_blake3: str

class KernelCubinDict(TypedDict):
    name: str
    is_kernel_entry: bool
    registers: int
    has_regcount: bool
    frame_bytes: int
    min_stack_bytes: int
    static_smem_bytes: int
    max_threads: tuple[int, int, int] | None

class SassAuditDict(TypedDict):
    local_loads: int
    local_stores: int
    has_spills: bool
    uses_tmem: bool
    setmaxnreg_ops: int
    wgmma_ops: int
    wgmma_mma_ops: int
    warpgroup_depbars: int
    warpgroup_depbar_zero: int
    wgmma_single_drains: int
    max_serialized_wgmma_run: int
    is_wgmma_serialized: bool
    uniform_spills: int
    uniform_fills: int
    r2ur_ops: int
    has_uniform_spills: bool
    tcgen05_ops: int

class AssembledCubinDict(TypedDict):
    target_sm: str
    cubin: bytes
    cubin_blake3: str
    elf_flags: int
    assembler_version: tuple[int, int, int]
    assembler_build_id: str
    assembler_binary_blake3: str
    kernels: list[KernelCubinDict]
    notes: list[tuple[str, str]]
    sass: SassAuditDict | None

class CubinInspectDict(TypedDict):
    elf_flags: int
    kernels: list[KernelCubinDict]

class FfiProbeSnapshot(TypedDict):
    instantiate_calls: int
    initialize_calls: int
    execute_calls: int
    record_calls: int
    record_create_calls: int
    record_update_calls: int
    kernel_registry_v0_6_found: bool
    record_v0_7_found: bool
    kernel_registry_already_loaded_hits: int
    donated_alias_verified_calls: int

class SkuBoundsSummaryDict(TypedDict):
    sku: str
    sms: int
    smsps: int
    clock_mhz: int
    dram_bytes_per_cycle: float | None
    l2_bytes_per_cycle: float | None
    l1_bytes_per_cycle: float | None
    sm_in_bytes_per_cycle: float | None
    tma_bytes_per_cycle: float | None
    tensor_macs_16_per_cycle: float | None
    tensor_macs_tf32_per_cycle: float | None
    tensor_macs_8_per_cycle: float | None
    tensor_macs_4_per_cycle: float | None
    tensor_macs_4_k96_per_cycle: float | None
    pipes: dict[str, tuple[int, int]]

class SkuRooflineBoundDict(TypedDict):
    spec: str
    gpu: str
    cycles: int
    seconds: float
    binding: str | None
    terms: list[tuple[str, str, int, float]]

class FactConflictDict(TypedDict):
    field: str
    json_value: float
    catalog_value: float
    measured_on: str | None
    reason: str

class ReconcileReportDict(TypedDict):
    sku_id: str
    target_isa: str
    target_generation: str
    target_device_kind: str
    json_part: str
    native_rows: int
    kind_counts: dict[str, int]
    row_kinds: list[tuple[str, str]]
    borrowed_rows: list[tuple[str, str]]
    conflicts: list[FactConflictDict]

class LaunchDescriptorDict(TypedDict):
    abi_version: int
    image_digest: str
    recipe_key: str
    target_sm: str
    entry_symbol: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    cluster: tuple[int, int, int]
    smem_bytes: int
    flags: int
    expected_args: int
    expected_rets: int

class BundleEntryDict(TypedDict):
    assembler_digest: str | None
    image_digest: str
    cubin_digest: str
    recipe_key: str
    target_sm: str
    entry_symbol: str
    smem_bytes: int
    reg_count: int
    frame_bytes: int
    uses_pdl: bool
    pdl_producer: bool
    pdl_consumer: bool
    required_features: int
    abi_spec: bytes
    param_signature: list[str]
    required_block: tuple[int, int, int]
    required_cluster: tuple[int, int, int]

class RegisterRaises:
    lowest: int
    highest: int
    step: int
    def __init__(self, lowest: int, highest: int, step: int) -> None: ...
    def below(self, registers: int) -> int: ...

SETMAXNREG: RegisterRaises

class Control:
    wait: float
    turn: float
    arrival: float
    retire: float
    product: float
    descriptor: float
    advance: float
    wide: float
    load_coordinates: float
    commit: float
    trip: float
    def __init__(
        self,
        wait: float,
        turn: float,
        arrival: float,
        retire: float,
        product: float,
        descriptor: float,
        advance: float,
        wide: float,
        load_coordinates: float,
        commit: float,
        trip: float,
    ) -> None: ...

class Multiprocessor:
    resident_threads: int
    resident_blocks: int
    registers: int
    thread_registers: int
    block_registers: int
    block_threads: int
    block_shared: int
    warp_threads: int
    register_step: int
    reserved_shared: int
    shared_bytes_per_clock: int
    issue_per_clock: int
    issue_interval: float | None
    resident_issue_share: float
    register_raises: RegisterRaises | None
    def __init__(
        self,
        resident_threads: int = ...,
        resident_blocks: int = ...,
        registers: int = ...,
        thread_registers: int = ...,
        block_registers: int = ...,
        block_threads: int = ...,
        block_shared: int = ...,
        warp_threads: int = ...,
        register_step: int = ...,
        reserved_shared: int = ...,
        shared_bytes_per_clock: int = ...,
        issue_per_clock: int = ...,
        issue_interval: float | None = ...,
        resident_issue_share: float = ...,
        register_raises: RegisterRaises | None = ...,
    ) -> None: ...
    def raises(self) -> RegisterRaises: ...

class Chain:
    span: float
    products: float
    columns: float
    mma_products: float
    mma_columns: float
    fences: float
    fence_bytes: float
    barriers: float
    copies: float
    copy_bytes: float
    whole_copies: float
    whole_copy_bytes: float
    stores: float
    store_bytes: float
    reduced_stores: float
    reduced_store_bytes: float
    exposed: float
    seconds: float
    stages: int
    @property
    def copied(self) -> bool: ...
    def __init__(
        self,
        span: float = 0.0,
        products: float = 0.0,
        columns: float = 0.0,
        mma_products: float = 0.0,
        mma_columns: float = 0.0,
        fences: float = 0.0,
        fence_bytes: float = 0.0,
        barriers: float = 0.0,
        copies: float = 0.0,
        copy_bytes: float = 0.0,
        whole_copies: float = 0.0,
        whole_copy_bytes: float = 0.0,
        stores: float = 0.0,
        store_bytes: float = 0.0,
        reduced_stores: float = 0.0,
        reduced_store_bytes: float = 0.0,
        exposed: float = 0.0,
        seconds: float = 0.0,
        stages: int = 1,
    ) -> None: ...
    def then(self, other: Chain) -> Chain: ...
    def whole(self) -> Chain: ...
    def times(self, count: float) -> Chain: ...
    def outlasts(self, other: Chain) -> bool: ...
    def replace(self, **kwargs: float | int) -> Chain: ...

class Work:
    flops: float
    operations: float
    exponentials: float
    conversions: float
    device_bytes: float
    l2_bytes: float
    compulsory_l2_bytes: float
    @property
    def compulsory_l2(self) -> float: ...
    device_reads: tuple[float, ...]
    shared_bytes: float
    tf32_flops: float
    span: float
    fp8_flops: float
    nvfp4_flops: float
    nvfp4_k96_flops: float
    kernels: float
    kept_bytes: float
    integer_operations: float
    integer_multiply_adds: float
    unpriced_operations: float
    fused_multiply_adds: float
    issue_excess: float
    shuffles: float
    global_reductions: float
    partial_reductions: float
    whole_reductions: float
    pair_reductions: float
    quad_reductions: float
    bulk_reductions: float
    control: float
    chains: tuple[Chain, ...]
    @property
    def has_lean_work(self) -> bool: ...
    def __init__(
        self,
        flops: float = 0.0,
        operations: float = 0.0,
        exponentials: float = 0.0,
        conversions: float = 0.0,
        device_bytes: float = 0.0,
        l2_bytes: float = 0.0,
        device_reads: Sequence[float] = (),
        shared_bytes: float = 0.0,
        tf32_flops: float = 0.0,
        span: float = 0.0,
        fp8_flops: float = 0.0,
        nvfp4_flops: float = 0.0,
        nvfp4_k96_flops: float = 0.0,
        kernels: float = 0.0,
        kept_bytes: float = 0.0,
        integer_operations: float = 0.0,
        integer_multiply_adds: float = 0.0,
        unpriced_operations: float = 0.0,
        fused_multiply_adds: float = 0.0,
        issue_excess: float = 0.0,
        shuffles: float = 0.0,
        global_reductions: float = 0.0,
        partial_reductions: float = 0.0,
        whole_reductions: float = 0.0,
        pair_reductions: float = 0.0,
        quad_reductions: float = 0.0,
        bulk_reductions: float = 0.0,
        control: float = 0.0,
        chains: Sequence[Chain] = (),
        compulsory_l2_bytes: float = 0.0,
    ) -> None: ...
    def __add__(self, other: Work) -> Work: ...
    def __radd__(self, other: Work | int) -> Work: ...
    def then(self, other: Work) -> Work: ...
    def replace(self, **kwargs: float | int | Sequence[float] | Sequence[Chain]) -> Work: ...

class Rates:
    tensor: float | None
    tf32: float | None
    eight: float | None
    nvfp4: float | None
    nvfp4_k96: float | None
    cuda: float | None
    special: float | None
    shared: float | None
    kept: float | None
    integer: float | None
    multiply_adds: float | None
    device: float | None
    l2: float | None
    reductions: float | None
    partial_reductions: float
    whole_reductions: float
    pair_reductions: float | None
    bulk_reductions: float | None
    issue: float | None
    fused: float | None
    def __init__(
        self,
        tensor: float | None,
        tf32: float | None,
        eight: float | None,
        nvfp4: float | None,
        nvfp4_k96: float | None,
        cuda: float | None,
        special: float | None,
        shared: float | None,
        kept: float | None,
        integer: float | None,
        multiply_adds: float | None,
        device: float | None,
        l2: float | None,
        reductions: float | None,
        partial_reductions: float,
        whole_reductions: float,
        pair_reductions: float | None,
        bulk_reductions: float | None,
        issue: float | None,
        fused: float | None,
    ) -> None: ...
    def _replace(self, **kwargs: float | None) -> Rates: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> float | None: ...
    def __iter__(self) -> Iterator[float | None]: ...

class UnitSeconds:
    tensor: float
    cuda: float
    special: float
    on_chip: float
    device: float
    integer: float
    reductions: float
    issue: float
    unpriced: float
    def __init__(
        self,
        tensor: float,
        cuda: float,
        special: float,
        on_chip: float,
        device: float,
        integer: float,
        reductions: float,
        issue: float,
        unpriced: float,
    ) -> None: ...
    def _replace(self, **kwargs: float) -> UnitSeconds: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> float: ...
    def __iter__(self) -> Iterator[float]: ...

class Serial:
    consumers: int
    ahead: float
    def __init__(self, consumers: int = 1, ahead: float = 0.0) -> None: ...
    def hidden(self, tensor: float, issue: float) -> float: ...
    def replace(self, **kwargs: int | float) -> Serial: ...

class MeasuredDict(TypedDict, total=False):
    fixed: float | None
    bytes_per_second: float | None
    launch: float | None
    handoff: float | None
    loaded_clock: float | None
    l2_bytes_per_second: float | None
    copy: tuple[float, float] | None
    summed_walks: bool

class MeasuredLike(Protocol):
    @property
    def fixed(self) -> float | None: ...
    @property
    def bytes_per_second(self) -> float | None: ...
    @property
    def launch(self) -> float | None: ...
    @property
    def handoff(self) -> float | None: ...
    @property
    def loaded_clock(self) -> float | None: ...
    @property
    def l2_bytes_per_second(self) -> float | None: ...
    @property
    def copy(self) -> tuple[float, float] | None: ...
    @property
    def summed_walks(self) -> bool: ...

class ClockedDict(TypedDict, total=False):
    step: float | None
    kernel_step: float | None
    product: tuple[float, float] | None
    barrier: float | None
    copy: tuple[float, float] | None
    mma: tuple[float, float] | None
    fence: tuple[float, float] | None
    store: tuple[float, float] | None
    store_reduce: tuple[float, float] | None
    gather: tuple[float, float] | None
    tmem_load: tuple[float, float] | None

class ClockedLike(Protocol):
    @property
    def step(self) -> float | None: ...
    @property
    def kernel_step(self) -> float | None: ...
    @property
    def product(self) -> tuple[float, float] | None: ...
    @property
    def barrier(self) -> float | None: ...
    @property
    def copy(self) -> tuple[float, float] | None: ...
    @property
    def mma(self) -> tuple[float, float] | None: ...
    @property
    def fence(self) -> tuple[float, float] | None: ...
    @property
    def store(self) -> tuple[float, float] | None: ...
    @property
    def store_reduce(self) -> tuple[float, float] | None: ...
    @property
    def gather(self) -> tuple[float, float] | None: ...

class Architecture:
    issuers: tuple[str, ...]
    tensor_rates: Mapping[str, int]
    multiprocessor: Multiprocessor | None
    vector_per_clock: float | None
    exponentials_per_clock: float | None
    integer_per_clock: float | None
    integer_multiply_adds_per_clock: float | None
    global_reduction_requests_per_clock: float | None
    whole_reduction_requests_per_clock: float | None
    pair_reduction_requests_per_clock: float | None
    l2_reduction_bytes_per_clock: float | None
    l2_shares_reductions: bool
    control: Control | None
    tma: bool
    dependent_launch: bool
    tmem_columns: int | None
    scoped_vmem: int | None
    vmem_bytes: int | None
    deep_left_copy: float
    cluster: int
    portable_max_cluster_ctas: int
    nonportable_max_cluster_ctas: int
    block_scales: bool
    float16: bool
    fp32_by_bf16_precise: bool
    accurate_exp: bool
    @property
    def family(self) -> str | None: ...
    @property
    def wgmma(self) -> bool: ...
    @property
    def fp8(self) -> bool: ...
    def __init__(
        self,
        issuers: Sequence[str],
        tensor_rates: Mapping[str, int] = ...,
        multiprocessor: Multiprocessor | None = ...,
        vector_per_clock: float | None = None,
        exponentials_per_clock: float | None = None,
        integer_per_clock: float | None = None,
        integer_multiply_adds_per_clock: float | None = None,
        global_reduction_requests_per_clock: float | None = None,
        whole_reduction_requests_per_clock: float | None = None,
        pair_reduction_requests_per_clock: float | None = None,
        l2_reduction_bytes_per_clock: float | None = None,
        l2_shares_reductions: bool = False,
        control: Control | None = None,
        tma: bool = False,
        dependent_launch: bool = False,
        tmem_columns: int | None = None,
        scoped_vmem: int | None = None,
        vmem_bytes: int | None = None,
        deep_left_copy: float = 1.0,
        cluster: int = 1,
        portable_max_cluster_ctas: int = 1,
        nonportable_max_cluster_ctas: int = 1,
        block_scales: bool = False,
        float16: bool = True,
        fp32_by_bf16_precise: bool = True,
        accurate_exp: bool = True,
    ) -> None: ...

class ResidualEstimate:
    physics_seconds: float
    mu_seconds: float
    sigma_seconds: float
    log_mu: float
    log_sigma: float
    @staticmethod
    def from_lognormal(
        physics_seconds: float, log_mu: float, log_sigma: float
    ) -> ResidualEstimate: ...

class CandidateSelection:
    prob_best: list[float]
    expected_regret: list[float]
    best_regret_index: int
    shortlist: list[int]

class GbdtMemberDict(TypedDict):
    base_score: float
    trees: list[list[tuple[int, int, int, float]]]

class GbdtDict(TypedDict):
    feature_dim: int
    oob_var: float
    min_target: float
    max_target: float
    members: list[GbdtMemberDict]

class ResidualCalibratorDict(TypedDict):
    global_bias: float
    global_var: float
    global_count: int
    min_log_residual: float
    max_log_residual: float
    sku_cells: dict[str, tuple[float, float, int]]
    family_cells: dict[str, tuple[float, float, int]]
    pair_cells: list[tuple[str, str, float, float, int]]
    feature_cell_counts: list[tuple[str, str, int]]
    min_gbdt_cell_rows: int
    gbdt: GbdtDict | None

class LaunchFeatureDict(TypedDict):
    work: Work
    programs: int
    resident: int
    warps: float
    live_regs: NotRequired[float]
    shared_bytes_cta: NotRequired[int]
    wave_slots: NotRequired[int]

class QuoteEmittedBaseDict(TypedDict):
    total: float
    calibrated: float | None
    launch_inputs: list[LaunchFeatureDict]

class QuoteEmittedByKernelDict(QuoteEmittedBaseDict):
    by_kernel: dict[str, float]

class QuoteEmittedPerKernelDict(QuoteEmittedBaseDict):
    per_kernel: list[tuple[str, float]]

class QuoteEmittedFullDict(QuoteEmittedByKernelDict):
    per_kernel: list[tuple[str, float]]

QuoteEmittedDict = (
    QuoteEmittedBaseDict
    | QuoteEmittedByKernelDict
    | QuoteEmittedPerKernelDict
    | QuoteEmittedFullDict
)

class FusedPriceDict(TypedDict):
    work: Work
    seconds: float
    extra: float

_ResidualObservation = (
    tuple[str, str, float, float]
    | tuple[str, str, float, float, Sequence[float] | None]
    | tuple[str, str, float, float, Sequence[float] | None, bool | None]
    | tuple[str, str, float, float, Sequence[float] | None, bool | None, str | None]
)

class HeldOutReport:
    rows: int
    mape: float
    log_rmse: float
    cells: dict[tuple[str, str], tuple[int, float]]
    groups: int
    pairwise_accuracy: float | None
    top1_regret_mean: float | None
    top1_regret_max: float | None

class ResidualCalibrator:
    global_bias: float
    global_var: float
    global_count: int
    min_log_residual: float
    max_log_residual: float
    has_gbdt: bool
    has_learned_splits: bool
    feature_dim: int | None
    min_gbdt_cell_rows: int
    feature_cell_counts: dict[tuple[str, str], int]
    sku_cells: dict[str, tuple[float, float, int]]
    family_cells: dict[str, tuple[float, float, int]]
    pair_cells: dict[tuple[str, str], tuple[float, float, int]]
    def __init__(
        self,
        global_bias: float = 0.0,
        global_var: float = 0.0,
        global_count: int = 0,
        min_log_residual: float = 0.0,
        max_log_residual: float = 0.0,
        sku_cells: Sequence[tuple[str, float, float, int]] = (),
        family_cells: Sequence[tuple[str, float, float, int]] = (),
        pair_cells: Sequence[tuple[str, str, float, float, int]] = (),
        feature_cell_counts: Sequence[tuple[str, str, int]] = (),
        min_gbdt_cell_rows: int = 8,
        gbdt: GbdtDict | None = None,
    ) -> None: ...
    @staticmethod
    def shipped() -> ResidualCalibrator: ...
    @staticmethod
    def pure_physics() -> ResidualCalibrator: ...
    @staticmethod
    def fit(
        observations: Iterable[_ResidualObservation],
        *,
        prior_weight: float = 1.0,
        family_shrinkage: float = 3.0,
        sku_shrinkage: float = 3.0,
        cell_shrinkage: float = 5.0,
        var_prior_weight: float = 4.0,
        min_gbdt_cell_rows: int = 8,
        gbdt_members: int = 16,
        gbdt_max_trees: int = 160,
        gbdt_learning_rate: float = 0.05,
        gbdt_max_leaf_nodes: int = 15,
        gbdt_max_depth: int = 6,
        gbdt_min_samples_leaf: int = 8,
        gbdt_l2: float = 1.0,
        gbdt_max_bins: int = 64,
        gbdt_seed: int = 0,
        gbdt_ranking_weight: float = 1.0,
        gbdt_ranking_sigma: float = 4.0,
    ) -> ResidualCalibrator: ...
    def gbdt_active_for(
        self,
        sku: str | None = None,
        family: str | None = None,
        features: Sequence[float] | None = None,
        base_is_rime: bool | None = None,
    ) -> bool: ...
    def predict(
        self,
        physics_seconds: float,
        sku: str | None = None,
        family: str | None = None,
        features: Sequence[float] | None = None,
        base_is_rime: bool | None = None,
    ) -> ResidualEstimate: ...
    @staticmethod
    def compare_schedules(
        observations: Iterable[_ResidualObservation],
        graphs: Iterable[ScheduleGraphDict],
        floors: Sequence[float],
        workloads: Sequence[tuple[str, str, str]],
        holdout: Literal["group", "sku", "cell"],
        workers: int,
        **options: float,
    ) -> list[list[float]]: ...
    @staticmethod
    def cross_validate(
        observations: Iterable[_ResidualObservation],
        folds: int | None = None,
        **options: float,
    ) -> tuple[HeldOutReport, list[ResidualEstimate]]: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> ResidualCalibrator: ...
    def digest(self) -> str: ...
    def to_dict(self) -> ResidualCalibratorDict: ...
    @staticmethod
    def from_dict(data: Mapping[str, object]) -> ResidualCalibrator: ...

class TargetHandle:
    generation: str
    device_kind: str
    shared_limit: int | None
    dense_peaks: dict[str, dict[str, float]]
    aliases: tuple[str, ...]
    multiprocessors: int | None
    clock_hz: float | None
    memory_bandwidth: float | None
    memory: int | None
    l2_bytes: int | None
    l2_partitions: int | None
    measured: dict[str, MeasuredDict]
    clocked: dict[str, ClockedDict]
    int8_triton_gemm: bool
    triton_gemm_fusions: bool
    dot_merger: bool
    vmem_rate: float | None
    compile_topology: str | None
    host_links: dict[str, float]
    provenance: list[tuple[str, str, str, str, str]]
    def __init__(
        self,
        generation: str,
        device_kind: str,
        shared_limit: int | None = None,
        dense_peaks: Mapping[str, Mapping[str, float]] | None = None,
        aliases: Sequence[str] = (),
        multiprocessors: int | None = None,
        clock_hz: float | None = None,
        memory_bandwidth: float | None = None,
        memory: int | None = None,
        l2_bytes: int | None = None,
        l2_partitions: int | None = None,
        measured: Mapping[str, MeasuredDict | MeasuredLike] | None = None,
        clocked: Mapping[str, ClockedDict | ClockedLike] | None = None,
        int8_triton_gemm: bool = False,
        triton_gemm_fusions: bool = True,
        dot_merger: bool = False,
        vmem_rate: float | None = None,
        compile_topology: str | None = None,
        host_links: Mapping[str, float] | None = None,
        provenance: Sequence[tuple[str, str, str, str, str]] | None = None,
        provenance_deps: Sequence[str] | None = None,
    ) -> None: ...
    STATE_SCHEMA_VERSION: int
    def replace(self, **kwargs: object) -> TargetHandle: ...
    def to_state_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_state_dict(state: Mapping[str, Any]) -> TargetHandle: ...
    def semantic_key(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def architecture(self) -> Architecture: ...
    def clocks(self) -> ClockedDict: ...
    def part(self) -> MeasuredDict | None: ...
    def measured_key(self) -> str | None: ...
    def clocked_key(self) -> str | None: ...
    def peaks_key(self) -> str | None: ...
    def host_link_rate(self) -> float | None: ...
    def memory_rate(self) -> float | None: ...
    def loaded_clock_hz(self) -> float | None: ...
    def l2_rate(self) -> float | None: ...
    def copy_latency(self) -> tuple[float, float] | None: ...
    def fixed_seconds(self) -> float | None: ...
    def launch_seconds(self) -> float | None: ...
    def summed_walks(self) -> bool: ...
    def handoff_seconds(self) -> float | None: ...
    def reference_workspace(self) -> int | None: ...
    def accurate_exp(self) -> bool: ...
    def shared_budget(self) -> int: ...
    def tensor_rate(self, mode: str) -> float | None: ...

class CanonSession:
    def __init__(self) -> None: ...
    def intern_or_alloc(
        self, obj_key: int, policy_ctx: int, kind: int, payload: bytes
    ) -> tuple[int, bool]: ...
    def alloc_node(self, kind: int, payload: bytes) -> int: ...
    def set_node_meta(self, node: int, kind: int, payload: bytes) -> None: ...
    def set_children(self, node: int, children: Sequence[int]) -> None: ...
    def finalize(self, root: int) -> tuple[str, dict[str, int]]: ...
    def finalize_config_key(self, domain: str, root: int) -> str: ...
    def finalize_digest_bytes(self, root: int) -> bytes: ...
    def finalize_many_digest_bytes(
        self, roots: Sequence[int]
    ) -> tuple[list[bytes], dict[str, int]]: ...

class HookRefused(ValueError):
    """Raised when `HookBuilder` rejects a hook outside Rime's element-program contract."""

class HookBuilder:
    """One element program (`rime_ptx::codegen::hooks`): each method returns the index of the value it makes,
    `finish` the program's canonical text, which a GEMM composite's `hook`/`prologue_a`/`prologue_b` carries."""

    def __init__(self, lanes: int, unsigned: Sequence[int] = ...) -> None: ...
    def lane(self, lane: int) -> int: ...
    def side(self, dtype_tag: str, group: bool, row: str, col: str) -> int: ...
    def declare(self, dtype_tag: str, group: bool, row: str, col: str) -> int: ...
    def entry(self, side: int, at: int) -> int: ...
    def coordinate(self, name: str, unsigned: bool = False) -> int: ...
    def constant(self, value: float) -> int: ...
    def integer(self, value: int) -> int: ...
    def convert(self, op: str, a: int) -> int: ...
    def unary(self, op: str, a: int) -> int: ...
    def binary(self, op: str, a: int, b: int) -> int: ...
    def not_(self, a: int) -> int: ...
    def select(self, predicate: int, a: int, b: int) -> int: ...
    def round(self, dtype_tag: str, a: int) -> int: ...
    def output(self, a: int, dtype_tag: str) -> None: ...
    def output_summed(self, a: int, span: int) -> None: ...
    def finish(self) -> str: ...

class HookProgramInfoDict(TypedDict):
    lanes: int
    unsigned: list[int]
    sides: list[
        tuple[
            str,
            bool,
            tuple[str, int, int, int],
            tuple[str, int, int, int],
        ]
    ]
    nodes: list[tuple[str, tuple[int, ...], str | None]]
    outputs: list[tuple[int, str, int | None]]

def hook_program_info(text: str) -> HookProgramInfoDict: ...
def row_chain_ops(ops_spec: str) -> list[tuple[str, tuple[int | float, ...]]]: ...
def block_scale_layout() -> tuple[int, int, int, tuple[int, int, int, int, int]]: ...
def packing_format(group: int, words: int, planes: Sequence[tuple[int, int, int]]) -> str: ...
def packing_parse(text: str) -> tuple[int, int, list[tuple[int, int, int]]]: ...

class RegionBuilder:
    def __init__(self) -> None: ...
    def add_aval(
        self,
        dtype: str,
        shape: Sequence[int],
        weak_type: bool,
        mesh_axes: Sequence[tuple[str, int, int | None]],
        partition_spec: Sequence[Sequence[str]],
        varying_axes: Sequence[str],
        memory_kind: str | None = None,
        spec_unreduced: Sequence[str] = ...,
        spec_reduced: Sequence[str] = ...,
        spec_unreduced_kind: str | None = None,
        memory_space: str | None = None,
        layout_bytes: bytes = ...,
        manual_unreduced: Sequence[str] = ...,
        manual_reduced: Sequence[str] = ...,
        manual_unreduced_kind: str | None = None,
    ) -> int: ...
    def add_var(self, aval_id: int) -> int: ...
    def add_boundary(
        self, kind_code: int, target_name: str, payload_digest_hex: str, replay_slot: int
    ) -> int: ...
    def add_region(
        self,
        constvars: Sequence[tuple[int, str, bool, int]],
        invars: Sequence[int],
        outvars: Sequence[tuple[str, int, str | None]],
        eqns: Sequence[
            tuple[
                str,
                Sequence[tuple[str, int, str | None]],
                Sequence[int],
                str,
                Sequence[str],
                Sequence[int],
                int | None,
            ]
        ],
        effects: Sequence[str],
    ) -> int: ...
    def semantic_key(
        self, root_region: int, numerics_policy: str, unsized_mesh: bool
    ) -> str: ...
    def region_count(self) -> int: ...
    def boundary_count(self) -> int: ...

_Entry = TypeVar("_Entry")

class StatedLeaf:
    """A leaf its caller states a value as (`StatedWalk`'s `ask`): a node kind's tag and its payload."""

    def __init__(self, kind: int, payload: bytes) -> None: ...

class StatedNode:
    """A node its caller states a value as: a node kind's tag, its payload and the values under it, each
    `(value, at, entry)`; `interned`, the object's node in its context, made once a walk."""

    def __init__(
        self,
        kind: int,
        payload: bytes,
        children: Sequence[tuple[object, str, object]],
        *,
        interned: bool = False,
    ) -> None: ...

class StatedWalk(Generic[_Entry]):
    """The walk of a Python value into its canonical graph: Python's own scalars, containers and records
    (`record_fields`), NumPy's arrays and dtypes; every other value `ask(value, at, entry)` states
    (`StatedLeaf`, `StatedNode`, or None for a container of a subclass). `known` states the objects its keys
    are the identities of; `refused` is the error a value with no form raises. `_Entry` is the caller's
    context of a value: the walk hands `ask` each entry its caller gave, at the root or beside a child, and
    reads none of it."""

    def __init__(
        self,
        ask: Callable[[object, str, _Entry], StatedLeaf | StatedNode | None],
        record_fields: Callable[[type], Sequence[str] | None],
        known: Mapping[int, object],
        refused: type[BaseException],
        *,
        unordered: bool = False,
        jax_values: bool = False,
        own: bool = True,
        sized: bool = True,
        placed: bool = True,
        here: bool = False,
        stated_functions: type | None = None,
        unstated: type[BaseException] | None = None,
    ) -> None: ...
    def digest(self, value: object, at: str, entry: _Entry) -> tuple[str, dict[str, int]]: ...
    def config_key(self, domain: str, value: object, at: str, entry: _Entry) -> str: ...

def canonical_parameter_key(
    value: object,
    *,
    domain: str,
    sized: bool = True,
    placed: bool = True,
    own: bool = True,
    resolve: Callable[[object], object] | None = None,
    stated_functions: type | None = None,
    unstated: type[BaseException] | None = None,
) -> tuple[str, tuple[object, ...]]: ...
def plain_key(
    value: object,
    *,
    domain: str,
    sized: bool = True,
    placed: bool = True,
    stated_functions: type | None = None,
    unstated: type[BaseException] | None = None,
) -> str | None: ...
def canonical_key(domain: str, value: object) -> str: ...
def blake3_array_fingerprint(dtype: str, shape: Sequence[int], raw_bytes: bytes) -> str: ...
def blake3_domain_bytes(domain: str, data: bytes) -> str: ...
def blake3_file(path: str) -> str: ...
def derive_target_artifact_key(
    semantic_key_hex: str,
    target_sm: str,
    target_facts_digest_hex: str,
    schedule_layout_digest_hex: str,
    compiler_options_digest_hex: str,
    abi_version: int,
    schema_version: int,
    rules_revision: int,
    assembler_version: tuple[int, int, int],
    assembler_build_id: str,
    assembler_binary_blake3_hex: str,
    assembler_flags: Sequence[str],
) -> str: ...
def derive_config_key(
    domain: str, canon_version: int, canon_digest_hex: str, unordered_cyclic_tie: bool
) -> str: ...
def derive_program_binding_key(
    program_text_digest: str,
    in_tree_digest: str,
    out_tree_digest: str,
    arg_types: Sequence[str] = ...,
    untold_attrs: Sequence[tuple[str, str]] = ...,
    compiler_options: Sequence[tuple[str, str]] = ...,
    hoisted_constant_digests: Sequence[str] = ...,
) -> str: ...
def derive_placed_program_key(
    program_binding_hex: str, device_ids: Sequence[int]
) -> str: ...
def derive_rung_program_key(
    record_version: int,
    traced_digest: str,
    code_digests: Sequence[str],
    splits: Sequence[int],
    mesh_shape: Sequence[tuple[str, int]],
    target_key: str,
    runtime_versions: Sequence[tuple[str, str]],
    allocator_env: Sequence[tuple[str, str]],
    remat_policy: str,
) -> str: ...
def derive_rung_record_key(
    rung_program_hex: str,
    device_limits: Sequence[str] = ...,
    xla_flags: Sequence[str] = ...,
) -> str: ...
def derive_ahead_artifact_key(
    generation: str,
    device_count: int,
    mesh_shape: Sequence[tuple[str, int]],
    build_target_digest: str,
    program_binding_hex: str,
    kernel_bundle_digest_hex: str | None = None,
    topology_digest: str | None = None,
    xla_flags: Sequence[str] = ...,
) -> str: ...
def fresh_local_exec_key() -> int: ...
def probe_ptxas_binary(ptxas_path: str, flags: Sequence[str]) -> PtxasProbe: ...
def assemble_and_inspect(
    ptx: str,
    target_sm: str,
    ptxas_path: str,
    scratch_dir: str,
    extra_flags: Sequence[str],
    nvdisasm_path: str | None = None,
) -> AssembledCubinDict: ...
MEMORY_PLAN_FORMAT: int
MEMORY_PLAN_COST_ANALYSIS_KEY: str
MEMORY_PLAN_ID_COST_ANALYSIS_KEY: str

class TensorLifetime:
    @property
    def storage(self) -> int: ...
    @property
    def first(self) -> int: ...
    @property
    def last(self) -> int: ...
    @property
    def complete(self) -> bool: ...
    @property
    def name(self) -> str | None: ...
    @property
    def source(self) -> str | None: ...
    @property
    def names(self) -> tuple[str, ...]: ...

class PlannedTensor:
    @property
    def storage(self) -> int: ...
    @property
    def memory_space(self) -> str: ...
    @property
    def in_workspace(self) -> bool: ...
    @property
    def bytes(self) -> int: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def number(self) -> int | None: ...
    @property
    def first(self) -> int | None: ...
    @property
    def last(self) -> int | None: ...
    @property
    def name(self) -> str | None: ...
    @property
    def source(self) -> str | None: ...
    @property
    def names(self) -> tuple[str, ...]: ...
    @property
    def lifetimes(self) -> tuple[TensorLifetime, ...]: ...

class PlannedStep:
    @property
    def kind(self) -> str: ...
    @property
    def reads(self) -> tuple[int, ...]: ...
    @property
    def writes(self) -> tuple[int, ...]: ...
    @property
    def data_reads(self) -> tuple[int, ...]: ...
    @property
    def fills(self) -> tuple[int, ...]: ...
    @property
    def name(self) -> str | None: ...
    @property
    def write_names(self) -> tuple[str | None, ...]: ...
    @property
    def collective(self) -> str | None: ...
    @property
    def replica_groups(self) -> tuple[tuple[int, ...], ...]: ...
    @property
    def overlaps_compute(self) -> bool: ...

class PlannedLoop:
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...
    @property
    def trip_count(self) -> int | None: ...
    @property
    def stacked(self) -> tuple[int, ...]: ...
    @property
    def stack_lifetimes(self) -> tuple[TensorLifetime, ...]: ...

class MemoryPlan:
    @classmethod
    def from_records(cls, records: Mapping[str, Any]) -> MemoryPlan: ...
    @property
    def format(self) -> int: ...
    @property
    def temporary_bytes(self) -> int: ...
    @property
    def steps(self) -> tuple[PlannedStep, ...]: ...
    @property
    def tensors(self) -> tuple[PlannedTensor, ...]: ...
    @property
    def loops(self) -> tuple[PlannedLoop, ...]: ...

def inspect_cubin_bytes(cubin: bytes) -> CubinInspectDict: ...
def memory_plan(source: Any) -> MemoryPlan: ...
def plan(serialized: bytes) -> str: ...
class CertifiedKernel: ...

def install_verified_image(
    kernel: CertifiedKernel,
    recipe_key_hex: str,
    ptxas_path: str,
    scratch_dir: str,
    extra_flags: list[str] = ...,
) -> str: ...
def import_external_image(
    cubin: bytes,
    recipe_key_hex: str,
    target_sm: str,
    entry_symbol: str,
    smem_bytes: int,
    reg_count: int = 0,
    frame_bytes: int = 0,
    uses_pdl: bool | None = None,
    required_features: int = 0,
    abi_spec: bytes | None = None,
    pdl_producer: bool | None = None,
    pdl_consumer: bool | None = None,
) -> str: ...
def encode_launch_descriptor(
    image_digest_hex: str,
    recipe_key_hex: str,
    target_sm: str,
    entry_symbol: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    cluster: tuple[int, int, int],
    smem_bytes: int,
    flags: int,
    num_inputs: int,
    num_outputs: int,
) -> str: ...
def decode_launch_descriptor(raw: bytes) -> LaunchDescriptorDict: ...
def set_persistent_cache_dir(dir: str | None = None, subdir: str | None = None) -> None: ...
def persistent_cache_dir() -> str | None: ...
def persistent_cache_location() -> tuple[str, str | None] | None: ...
def install_schedule_ref(schedule_key_hex: str, image_digest_hex: str) -> None: ...
def lookup_schedule_ref_verified(schedule_key_hex: str) -> BundleEntryDict | None: ...
def export_kernel_bundle(digest_hexes: Sequence[str]) -> bytes: ...
def install_kernel_bundle(bundle_bytes: bytes) -> int: ...
def install_kernel_bundle_entries(bundle_bytes: bytes) -> tuple[int, list[BundleEntryDict]]: ...
def inspect_kernel_bundle(bundle_bytes: bytes) -> tuple[int, list[str]]: ...
def inspect_kernel_bundle_entries(bundle_bytes: bytes) -> tuple[int, list[BundleEntryDict]]: ...
def has_verified_image(digest_hex: str) -> bool: ...
def clear_image_registry() -> None: ...
def image_registry_count() -> int: ...
def ffi_handler_capsule(target_name: str) -> object: ...
def reset_ffi_probe() -> None: ...
def ffi_probe_snapshot() -> FfiProbeSnapshot: ...

def facts_capability(generation: str) -> tuple[int, int] | None: ...
def facts_architecture_for(generation: str) -> Architecture | None: ...
def facts_family_for(generation: str) -> str | None: ...
def facts_catalog_targets() -> dict[str, TargetHandle]: ...
def facts_catalog_skus() -> dict[tuple[str, str], TargetHandle]: ...
def facts_target_by_sku(sku_id: str, isa: str) -> TargetHandle: ...
def facts_sku_of(
    identifier: str, generation: str | None = None, pinned_only: bool = False
) -> str | None: ...
def facts_resolve_generation(identifier: str) -> str | None: ...
class PlanDescription(TypedDict):
    family: str
    arithmetic: str | None
    fused: bool | None
    parts: list[str]

def describe_plan_b64(plan_b64: str) -> PlanDescription | None: ...
def describe_custom_call_attributes(attrs: str) -> PlanDescription | None: ...
def facts_has_pinned_facts(sku: str) -> bool: ...
def facts_sku_bounds_summary(sku: str) -> SkuBoundsSummaryDict: ...
def facts_sku_roofline_bound(
    sku: str,
    spec: str,
    *,
    dram_bytes: int = 0,
    l2_bytes: int = 0,
    l1_bytes: int = 0,
    sm_in_bytes: int = 0,
    tma_bytes: int = 0,
    macs_16: int = 0,
    macs_tf32: int = 0,
    macs_8: int = 0,
    macs_4: int = 0,
    macs_4_k96: int = 0,
    macs_f64: int = 0,
    issued_warps: int = 0,
    pipe_warps: Mapping[str, int] = ...,
    chain_latencies: Sequence[int] = (),
) -> SkuRooflineBoundDict: ...
def facts_select_candidates(
    estimates: Sequence[ResidualEstimate],
    min_prob_best: float = 0.05,
    num_draws: int = 256,
    seed: int = 0,
) -> CandidateSelection: ...
def facts_held_out_report(
    observations: Sequence[_ResidualObservation], estimates: Sequence[ResidualEstimate]
) -> HeldOutReport: ...
def facts_extract_residual_features(
    sku: str,
    launches: Sequence[LaunchFeatureDict],
    rime_seconds: float | None = None,
    sm_clock_mhz: float | None = None,
) -> tuple[float, list[float]]: ...
def facts_quote(sku: str, family: str, launches: Sequence[LaunchFeatureDict], analytic: float) -> float: ...
def facts_calibrated_seconds(
    target: object,
    family: str,
    launches: Sequence[LaunchFeatureDict],
    physics_seconds: float,
    *,
    profile: NodeSiliconProfile | None = None,
) -> float: ...
@overload
def facts_quote_emitted(
    launches: Sequence[object],
    target: object,
    *,
    family: str | None = None,
    profile: NodeSiliconProfile | None = None,
    by_kernel: Literal[True] = True,
    per_kernel: Literal[False] = False,
) -> QuoteEmittedByKernelDict: ...
@overload
def facts_quote_emitted(
    launches: Sequence[object],
    target: object,
    *,
    family: str | None = None,
    profile: NodeSiliconProfile | None = None,
    by_kernel: Literal[True] = True,
    per_kernel: Literal[True],
) -> QuoteEmittedFullDict: ...
@overload
def facts_quote_emitted(
    launches: Sequence[object],
    target: object,
    *,
    family: str | None = None,
    profile: NodeSiliconProfile | None = None,
    by_kernel: Literal[False],
    per_kernel: Literal[True],
) -> QuoteEmittedPerKernelDict: ...
@overload
def facts_quote_emitted(
    launches: Sequence[object],
    target: object,
    *,
    family: str | None = None,
    profile: NodeSiliconProfile | None = None,
    by_kernel: Literal[False],
    per_kernel: Literal[False] = False,
) -> QuoteEmittedBaseDict: ...
@overload
def facts_quote_emitted(
    launches: Sequence[object],
    target: object,
    *,
    family: str | None = None,
    profile: NodeSiliconProfile | None = None,
    by_kernel: bool = True,
    per_kernel: bool = False,
) -> QuoteEmittedDict: ...
def facts_rank_key(sku: str, family: str, launches: Sequence[LaunchFeatureDict], analytic: float) -> float: ...
def facts_is_free_primitive(prim_name: str) -> bool: ...
def facts_operation_prim_names() -> list[str]: ...
def facts_reduction_prim_names() -> list[str]: ...
def facts_special_prim_names() -> list[str]: ...
def facts_extra_elementwise_prim_names() -> list[str]: ...
def facts_form_prim_names() -> list[str]: ...
def facts_dtype_lossless_in(src_name: str, dst_name: str) -> bool: ...
def facts_dtype_round_trips_in(src_name: str, dst_name: str) -> bool: ...
def reconcile_nvgpu_lean_facts(json_text: str, sku_id: str, isa: str) -> ReconcileReportDict: ...
def facts_followed(first: Sequence[Chain], then: Sequence[Chain]) -> tuple[Chain, ...]: ...
def facts_repeated(w: Work, count: float) -> Work: ...
def facts_most(works: Sequence[Work]) -> Work: ...
def facts_multiplied(field: str, flops: float) -> Work: ...
def facts_issued(w: Work) -> float: ...
def facts_nvfp4_product(rows_columns: int, depth: int, wide: bool) -> Work: ...
def facts_rates(target: object, *, device: bool) -> Rates: ...
def facts_core_rates(target: object) -> Rates: ...
def facts_units(w: Work, at: Rates) -> tuple[UnitSeconds, tuple[float, ...]]: ...
def facts_latency_bound(w: Work, at: Rates, target: object, *, held: float) -> float: ...
def facts_spanned(w: Work, latency: float | None) -> tuple[float, float]: ...
def facts_step_latency(target: object, *, device: bool) -> float | None: ...
def facts_path(w: Work, target: object) -> float: ...
def facts_chained(w: Work, target: object) -> float: ...
def facts_waited_whole(w: Work, target: object) -> float: ...
def facts_core_computed(w: Work, target: object) -> float: ...
def facts_copy_exposed(copied: float, ran: float, target: object) -> float: ...
def facts_grouped(on_units: UnitSeconds, target: object) -> UnitSeconds: ...
def facts_overlapped(on_units: UnitSeconds, target: object, waited: float = 0.0) -> float: ...
def facts_walked(w: Work, target: object) -> float: ...
def facts_seconds(w: Work, target: object) -> float: ...
def facts_wave(multiprocessors: int | None, resident: int) -> int: ...
def facts_spread_int(programs: int, over: int) -> int: ...
def facts_waved_spans(
    blocks: int, programs: int, wave_size: int, fewest: int = 1, each: int = 0, joined: int = 0
) -> int: ...
def facts_sharing(programs: int, resident: int, target: object) -> int: ...
def facts_busiest_programs(programs: int, wave_size: int, multiprocessors: int) -> int: ...
def facts_streamed(
    per_program_bytes: float, busiest: int, bandwidth: float, multiprocessors: int
) -> float: ...
def facts_launch_seconds(
    w: Work,
    programs: int,
    target: object,
    *,
    resident: int = 1,
    warps: float = 0.0,
    serial: Serial | None = None,
) -> float: ...
def facts_fused_pieces(w: Work, target: object, *, calibrated: bool = True) -> tuple[float, ...]: ...
def facts_fused_spanned(w: Work, target: object, *, calibrated: bool = True) -> float: ...
def facts_fused_unpriced(w: Work, target: object) -> tuple[float, ...]: ...
def facts_walk_pieces(w: Work, target: object) -> tuple[float, ...]: ...
def facts_walk_unpriced(w: Work, target: object) -> tuple[float, ...]: ...
def facts_walk_tiebreak(w: Work, target: object) -> float: ...
def facts_cheaper_values(
    form_value: float,
    form_unpriced: Sequence[float],
    than_value: float,
    than_unpriced: Sequence[float],
) -> bool: ...
def facts_mosaic_division() -> Work: ...
def facts_ieee_division() -> Work: ...
def facts_polynomial_form(prim_name: str) -> Work | None: ...
def facts_kernel_form(kind: str | None, prim_name: str) -> Work | None: ...
def facts_xla_form(prim_name: str) -> Work | None: ...
def facts_conversion_form(src_dtype: str, dst_dtype: str) -> Work | None: ...
def facts_software_division(is_cuda_mp: bool, kind: str | None) -> Work: ...
def facts_tpu_passes(precision_name: str) -> int | None: ...
def facts_tpu_algorithm_precision(preset_name: str) -> str | None: ...
def facts_mode_work_field(mode: str) -> str: ...
def facts_product_mode(
    target: object,
    dot_arith: tuple[bool, int, int, int] | None,
    tpu_preset_name: str | None,
    lhs_dtype: str,
    rhs_dtype: str,
    precision_names: Sequence[str],
    asks_default: bool,
) -> tuple[str, int]: ...
def facts_operation_work(
    prim_name: str,
    in_dtypes: Sequence[str],
    in_elements: Sequence[float],
    out_dtypes: Sequence[str],
    out_elements: Sequence[float],
    target: object,
    forms_kind: str | None = None,
    custom_form_override: Work | None = None,
    fp32_override: bool | None = None,
    reduce_precision_bits: tuple[int, int] | None = None,
    int_pow_exponent: int | None = None,
    convert_new_dtype: str | None = None,
    dot_contracted_elements: float | None = None,
    dot_arith: tuple[bool, int, int, int] | None = None,
    dot_tpu_preset: str | None = None,
    dot_precision_names: Sequence[str] = ...,
    dot_asks_default: bool = False,
) -> Work: ...
def facts_laid_reduction(
    prim_name: str,
    dtype_name: str,
    capability: tuple[int, int] | None,
    warp_spread_in: int,
    warp_spread_out: int,
    lane_spread_in: int,
    lane_spread_out: int,
    every_lane: bool,
    given_elements: int,
    kept_elements: int,
    kept_registers: int,
    reduced_vector_length: int,
    threads: int,
) -> Work | None: ...

# Stage 2b: Native Rust algebra engine (`rime-algebra`)
ALGEBRA_NOTHING: int
ALGEBRA_UNIT: int
ALGEBRA_NOWHERE: Apart
ALGEBRA_WHOLE: Apart
ALGEBRA_STORE_FORMAT_VERSION: int
ALGEBRA_VERDICT_FORMAT: int
ALGEBRA_MAX_VERDICT_BYTES: int

class GreedyDearerError(ValueError): ...
class StoreTornError(ValueError): ...

class Apart:
    floor: int | None
    sign: int
    number: bool
    finite: bool
    unit_norm: bool
    dyadic_scale: bool
    nonzero_floor: int | None
    def __init__(
        self,
        floor: int | None = None,
        sign: int = 0,
        number: bool = False,
        finite: bool = False,
        unit_norm: bool = False,
        dyadic_scale: bool = False,
        nonzero_floor: int | None = None,
    ) -> None: ...
    @property
    def above(self) -> int | None: ...
    @property
    def positive(self) -> bool: ...
    def _replace(
        self,
        *,
        floor: int | None = ...,
        sign: int = ...,
        number: bool = ...,
        finite: bool = ...,
        unit_norm: bool = ...,
        dyadic_scale: bool = ...,
        nonzero_floor: int | None = ...,
    ) -> Apart: ...

class NormTrack:
    def __init__(self) -> None: ...
    def record_lossless_cast(self, src: int, out: int) -> None: ...
    def record_square(self, src: int, out: int, minexp: int, src_finite: bool) -> None: ...
    def record_reduce_sum(
        self, src: int, out: int, in_rank: int, axes: Sequence[int], out_minexp: int
    ) -> None: ...
    def propagate_layout(
        self,
        src: int,
        out: int,
        in_shape: Sequence[int],
        out_shape: Sequence[int],
        broadcast_dims: Sequence[int] | None = None,
    ) -> None: ...
    def record_add_or_max(self, is_max: bool, cand: int, other_apart: Apart, out: int) -> None: ...
    def record_root(self, is_rsqrt: bool, src: int, out: int) -> None: ...
    def check_unit_scale(
        self,
        is_mul: bool,
        scaled: int,
        scaled_shape: Sequence[int],
        scaled_finite: bool,
        divisor: int,
        out_shape: Sequence[int],
        out_dtype: str,
    ) -> tuple[int, Apart] | None: ...
    def child(self, pairs: Sequence[tuple[int, int]]) -> NormTrack: ...

class SoftmaxTrack:
    def __init__(self) -> None: ...
    def mark_neg_inf(self, var: int) -> None: ...
    def is_neg_inf(self, var: int) -> bool: ...
    def mark_zero(self, var: int) -> None: ...
    def is_zero(self, var: int) -> bool: ...
    def record_select_zero(self, src: int, out: int) -> None: ...
    def passthrough(self, src: int, out: int) -> None: ...
    def record_reduce_max(self, src: int, out: int, in_rank: int, axes: Sequence[int]) -> None: ...
    def record_max_with_neg_inf(self, cand: int, out: int) -> None: ...
    def propagate_layout(
        self,
        src: int,
        out: int,
        in_shape: Sequence[int],
        out_shape: Sequence[int],
        broadcast_dims: Sequence[int] | None = None,
    ) -> None: ...
    def step_sub(
        self,
        left: int,
        left_shape: Sequence[int],
        right: int,
        out: int,
        out_shape: Sequence[int],
        out_dtype: str,
        bound: int | None,
        proved: Apart,
    ) -> tuple[int | None, Apart]: ...
    def record_exp(self, src: int, out: int) -> None: ...
    def step_reduce_sum(
        self,
        src: int,
        axes: Sequence[int],
        out_dtype: str,
        bound: int | None,
        proved: Apart,
    ) -> tuple[int | None, Apart]: ...
    def child(self, pairs: Sequence[tuple[int, int]]) -> SoftmaxTrack: ...

class RuleFamilyAstDict(TypedDict):
    name: str
    rules: list[dict[str, object]]

class RulesetAstDict(TypedDict):
    name: str
    egglog_id: str
    rounding: str
    dev: bool
    aid: bool
    max_lhs_depth: int
    root_primitives: list[str]
    families: list[RuleFamilyAstDict]

class RimeCompiledRuleset:
    @property
    def id(self) -> str: ...
    @property
    def rule_count(self) -> int: ...

class SchemaIdsDict(TypedDict):
    ctors: dict[str, int]
    ctor_sorts: dict[str, str]
    funcs: dict[str, int]
    rels: dict[str, int]
    node_tags: dict[str, int]
    seed_tags: dict[str, int]
    dag_tags: dict[str, int]

class CheckedDagDict(TypedDict):
    root: int
    nodes: list[tuple[object, ...]]

class VerdictTelemetryDict(TypedDict):
    held: int
    solved: int
    refused: int
    unkeyable: int
    write_failed: int

EquivalenceStatus = Literal["not_equal", "exact", "reorders", "bounded", "uncertified"]

class ReplayVerdictDict(TypedDict):
    status: Literal[
        "exact", "reorders", "bounded", "token_symbolic", "chunk_algebraic", "conditional", "uncertified"
    ]
    proved: bool
    claim_levels: list[str]
    requires_numerical_check: bool
    rule_steps: int
    input_unions_used: int
    input_facts_used: int
    step_count: int

class NativeExtractedRegionDict(TypedDict):
    report: SaturationReportDict
    before_cost: list[CostLevelDict] | None
    before_work: Work | None
    total_cost: list[CostLevelDict]
    total_work: Work
    total_seq_work: Work
    total_extra: float
    dag: CheckedDagDict
    stable: tuple[CheckedDagDict, list[CostLevelDict]] | None
    variants: list[tuple[CheckedDagDict, list[CostLevelDict]]]
    per_root_variants: list[list[tuple[CheckedDagDict, list[CostLevelDict]]]]
    solver_within_tol: bool
    certified_global: bool
    replay_verdict: ReplayVerdictDict
    stable_replay_verdict: ReplayVerdictDict | None
    variant_replay_verdicts: list[ReplayVerdictDict]
    per_root_replay_verdicts: list[list[ReplayVerdictDict]]
    verdict_telemetry: VerdictTelemetryDict

class NativeMultiExtractDict(TypedDict):
    report: SaturationReportDict
    extractions: list[NativeExtractedRegionDict]

class NativeTracedPriceDict(TypedDict):
    cost: list[CostLevelDict]
    work: Work
    dag: CheckedDagDict

class NativeScanTokenDict(TypedDict):
    report: SaturationReportDict
    dags: list[CheckedDagDict | None]
    replay_verdicts: list[ReplayVerdictDict | None]

class NativeScanChunkDict(TypedDict):
    total_cost: list[CostLevelDict]
    certified_global: bool
    replay_verdict: ReplayVerdictDict
    report: SaturationReportDict
    dag: CheckedDagDict
    critical_work: Work
    verdict_telemetry: VerdictTelemetryDict

class NativeDerivationPlanDict(TypedDict):
    report: SaturationReportDict
    accumulating: list[int]
    adding: list[int]
    rescaling: list[int]
    merging: list[int]
    extraction: NativeExtractedRegionDict

class RimeNativeSession:
    def __init__(self) -> None: ...
    def ingest_delta(
        self,
        nodes: Sequence[tuple[object, ...]],
        seeds: Sequence[tuple[object, ...]],
        roots: Sequence[tuple[str, int]] = ...,
    ) -> dict[str, int]: ...
    def node_count(self) -> int: ...
    def check_rel(self, rel_id: int, node_args: Sequence[int]) -> bool: ...
    def has_func(self, func_id: int, node_args: Sequence[int]) -> bool: ...
    def lookup_i64(self, func_id: int, node_args: Sequence[int]) -> int | None: ...
    def lookup_str(self, func_id: int, node_args: Sequence[int]) -> str | None: ...
    def lookup_i64_vec(self, func_id: int, node_args: Sequence[int]) -> list[int] | None: ...
    def saturate_term(
        self,
        admitted_rulesets: Sequence[str] = ...,
        equations: int = ...,
        depth: int = ...,
        growth: int = ...,
        iter_depth: int = ...,
        extra_rulesets: Sequence[tuple[str, RimeCompiledRuleset]] | None = None,
    ) -> SaturationReportDict: ...
    def run_walking_closure(self, scaled: bool, moments: bool) -> tuple[bool, int]: ...
    def run_plain_walked(self) -> tuple[bool, int]: ...
    def run_derivation_plan(
        self,
        scaled: bool,
        rescaling_decoupled: bool,
        moments: bool,
        admitted_rulesets: Sequence[str],
        equations: int,
        depth: int,
        root_node_ids: Sequence[int],
        step_node_ids: Sequence[int],
        merge_node_ids: Sequence[int],
        target: object,
        leaves: Mapping[int, Mapping[str, object]],
        params: Sequence[Mapping[str, object]],
        extra_rulesets: Sequence[tuple[str, RimeCompiledRuleset]] | None = None,
        growth: int = ...,
        iter_depth: int = ...,
        exact: bool = False,
        checked: bool = False,
        exact_step_budget: int = ...,
        literals: Sequence[tuple[Sequence[int], str]] | None = None,
        expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
        states: Sequence[tuple[Sequence[int], str]] | None = None,
        rescaled_ops: Sequence[str] | None = None,
        oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
        verdict_writable_dir: str | None = None,
        verdict_fallback_dirs: Sequence[str] = ...,
    ) -> NativeDerivationPlanDict: ...
    def __enter__(self) -> RimeNativeSession: ...
    def __exit__(
        self,
        exc_type: object = None,
        exc_val: object = None,
        exc_tb: object = None,
    ) -> None: ...

class SmtObligationDict(TypedDict):
    ruleset: str
    family: str
    rule_index: int
    action_index: int
    lhs_smt: str
    rhs_smt: str
    discharged_facts: list[str]
    smtlib2: str

class SmtNonSmtDict(TypedDict):
    ruleset: str
    family: str
    rule_index: int
    action_index: int
    reason: str
    detail: str

class SmtAuditDict(TypedDict):
    rulesets_audited: list[str]
    obligations: list[SmtObligationDict]
    classified_non_smt: list[SmtNonSmtDict]

class ContractionSumsPlanDict(TypedDict):
    extent: list[int]
    axes: list[int]
    spreads: tuple[list[int], list[int]]
    laid: tuple[list[int], list[int]] | None

class SaturationReportDict(TypedDict):
    equations: int
    admitted: list[str]
    fired: dict[str, int]
    node_limit: int
    iter_limit: int
    iterations: int
    nodes: int
    limited: bool

class CostLevelDict(TypedDict):
    summed: list[float]
    peak: float
    added: float
    valued: float

class TracedRegionPriceDict(TypedDict):
    cost: list[CostLevelDict]
    work: Work

def algebra_rulesets_ast() -> list[RulesetAstDict]: ...
def algebra_facts_ruleset_ast() -> RulesetAstDict: ...
def algebra_scan_rulesets_ast(
    coupled: bool = False,
    corrects: bool = False,
    scalar: bool = False,
    values_read: bool = False,
    apart: int = 0,
    across: bool = False,
    before: bool = False,
    erased: bool = False,
    tokens: int = 64,
    keys: int = 64,
    values: int = 64,
    readout_stride: int = 1,
) -> dict[str, object]: ...
def algebra_smt_obligations(exact_only: bool = False) -> list[SmtObligationDict]: ...
def algebra_smt_audit() -> SmtAuditDict: ...
def algebra_smt_audit_runtime(
    name: str, families: Sequence[Mapping[str, object]]
) -> SmtAuditDict: ...
def algebra_product_work(
    rows: int,
    depth: int,
    columns: int,
    count: int,
    dtype: str,
    precision_names: Sequence[str],
    asks_default: bool,
    dot_arith: tuple[bool, int, int, int] | None,
    target: object,
    dot_tpu_preset: str | None = None,
) -> Work: ...
def algebra_plan_contraction_sums(
    lhs_contracted: Sequence[int],
    rhs_contracted: Sequence[int],
    lhs_batch: Sequence[int],
    rhs_batch: Sequence[int],
    left: Sequence[int],
    right: Sequence[int],
) -> ContractionSumsPlanDict: ...
def facts_price_fused_equations(
    equations: Sequence[Mapping[str, object]],
    leaf_bytes: Sequence[float],
    target: object,
    *,
    min_kernels: float = 1.0,
    forms_kind: str | None = None,
) -> FusedPriceDict: ...
def algebra_dtype_limits(dtype_name: str) -> tuple[int, int] | None: ...
def algebra_reduction_fact(
    prim_name: str,
    out_dtype: str | None,
    operand_dtype: str | None,
    is_bool_cast: bool,
    length: int,
) -> tuple[int, bool]: ...
def algebra_contraction_fact(length: int) -> tuple[int, bool]: ...
def algebra_store_key_hex(name: str) -> str: ...
def algebra_store_encode(key_hex: str, payload: bytes) -> bytes: ...
def algebra_store_decode(key_hex: str, raw: bytes) -> bytes: ...
def algebra_store_write_file(path: str, key_hex: str, payload: bytes) -> None: ...
def algebra_store_read_file(path: str, key_hex: str) -> bytes | None: ...
def algebra_store_read_from_dirs(
    dirs: Sequence[str], filename: str, key_hex: str
) -> tuple[str, bytes] | None: ...
def algebra_store_verify_verdict_bytes(name: str, raw: bytes) -> bool: ...
def algebra_store_verify_verdict_file(name: str, path: str) -> bool: ...
def algebra_log2_ceil(value: float) -> int: ...
def algebra_floor_log2(value: float) -> int: ...
def algebra_count_log2_ceil(n: int) -> int: ...
def algebra_within(bound: int | None, dtype: str) -> bool: ...
def algebra_held_apart(apart: Apart, dtype: str | None = None) -> Apart: ...
def algebra_declared_interval_apart(low: float, high: float) -> Apart: ...
def algebra_constant_float_apart(values: Sequence[float], is_scalar_f32: bool) -> Apart: ...
def algebra_side_matches(held: Apart, bound: int | None, side: int) -> bool: ...
def algebra_shared_sign(operands: Sequence[Apart], bounds: Sequence[int | None]) -> int: ...
def algebra_keeps_sign(given: str, made: str) -> bool: ...
def algebra_lossless_float_cast(given: str, made: str) -> bool: ...
def algebra_extremes(name: str, operands: Sequence[Apart], bounds: Sequence[int | None]) -> Apart: ...
def algebra_transcendental_apart(name: str, first: Apart, bound: int | None) -> Apart: ...
def algebra_power_apart(power: int, operand: Apart, bound: int | None, dtype: str) -> Apart: ...
def algebra_apart_bound(
    name: str,
    operands: Sequence[int | None],
    apart: Sequence[Apart],
    dtype: str,
    int_power: int | None = None,
) -> int | None: ...
def algebra_concat_facts(
    operands: Sequence[Apart],
    bounds: Sequence[int | None],
    dtype: str | None = None,
    keep_unit: bool = False,
) -> tuple[int | None, Apart]: ...
def algebra_reshape_kept(
    kept: Sequence[int | None], in_shape: Sequence[int], out_shape: Sequence[int]
) -> list[int | None] | None: ...
def algebra_broadcast_kept(
    kept: Sequence[int | None],
    in_shape: Sequence[int],
    out_shape: Sequence[int],
    dims: Sequence[int],
) -> list[int | None]: ...
def algebra_aligned_unit_axes(kept: Sequence[int | None], rank: int) -> bool: ...
def algebra_transfer_equation_proof(
    name: str,
    out_dtype: str,
    operands: Sequence[Apart],
    bounds: Sequence[int | None],
    src_dtype: str | None = None,
    any_complex_input: bool = False,
    reduced_count: int | None = None,
    int_power: int | None = None,
    dot_contracted_len: int | None = None,
    dot_slack: int | None = None,
) -> tuple[int | None, Apart]: ...
NONLANG_OP_SLICE: int
NONLANG_OP_DYNAMIC_SLICE: int
NONLANG_OP_STOP_GRADIENT: int
NONLANG_OP_CONCATENATE: int
REFINE_OP_OTHER: int
REFINE_OP_CONVERT: int
REFINE_OP_SELECT_N: int
REFINE_OP_LOG: int
def algebra_transfer_nonlang_proof(
    op_tag: int,
    out_dtype: str | None,
    out_rank: int,
    operands: Sequence[Apart],
    bounds: Sequence[int | None],
    concat_dim: int | None = None,
) -> tuple[int | None, Apart]: ...
def algebra_refine_equation_proof(
    op_tag: int,
    bound: int | None,
    proved: Apart,
    out_dtype: str | None = None,
    src_apart: Apart | None = None,
    select_false_apart: Apart | None = None,
    nan_guard: tuple[Apart, int | None, Apart, int | None, bool] | None = None,
    src_is_logistic: bool = False,
) -> tuple[int | None, Apart]: ...
def algebra_merge_proven(
    out_dtype: str,
    local_bound: int | None,
    local_apart: Apart,
    ext_bound: int | None,
    ext_raw_apart: Apart,
) -> tuple[int | None, Apart]: ...
def algebra_axis_moves(
    prim_name: str,
    kind: str | None = None,
    broadcast_dimensions: Sequence[int] | None = None,
    permutation: Sequence[int] | None = None,
    squeeze_dimensions: Sequence[int] | None = None,
    reshape_new_sizes: Sequence[int] | None = None,
    reshape_dimensions: Sequence[int] | None = None,
    reduce_axes: Sequence[int] | None = None,
    dot_lhs_contracted: Sequence[int] | None = None,
    dot_rhs_contracted: Sequence[int] | None = None,
    dot_lhs_batch: Sequence[int] | None = None,
    dot_rhs_batch: Sequence[int] | None = None,
    layout: Sequence[int] | None = None,
) -> list[list[int | None]] | None: ...
def algebra_lag_cancels(
    nodes_py: Sequence[Mapping[str, object]],
    literals_py: Sequence[tuple[bool, float | None]],
    param_moves: Sequence[Sequence[Sequence[int | None]] | None],
    outputs: Sequence[int],
    maxima: Sequence[int],
    sums: Sequence[int],
    lag_val: float,
) -> bool: ...
def algebra_schema_ids() -> SchemaIdsDict: ...
def native_algebra_oracle_identity(
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
) -> (
    tuple[
        str,
        tuple[int, int, int],
        tuple[tuple[str, bool | int | float | str], ...],
        tuple[tuple[str, bool | int | float | str], ...],
        float,
        int,
    ]
    | None
): ...
def native_algebra_saturate_and_extract(
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    equations: int,
    depth: int,
    admitted_rulesets: Sequence[str],
    target: object,
    schedule: str,
    leaves: Mapping[int, Mapping[str, object]],
    params: Sequence[Mapping[str, object]],
    growth: int = ...,
    iter_depth: int = ...,
    stable: bool = False,
    forbid_derivation_markers: bool = False,
    forms_kind: str | None = None,
    exact: bool = False,
    exact_if_fired: str | None = None,
    checked: bool = False,
    exact_step_budget: int = ...,
    max_variants: int = ...,
    extra_rulesets: Sequence[tuple[str, RimeCompiledRuleset]] | None = None,
    root_name: str | None = None,
    compute_before: bool = False,
    also_extract_stable: bool = False,
    per_root_variants: int = ...,
    literals: Sequence[tuple[Sequence[int], str]] | None = None,
    expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    verdict_writable_dir: str | None = None,
    verdict_fallback_dirs: Sequence[str] = ...,
) -> NativeExtractedRegionDict: ...
def native_algebra_saturate_and_extract_multi(
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    equations: int,
    depth: int,
    fact_rulesets: Sequence[str],
    step_rulesets: Sequence[str],
    target: object,
    leaves: Mapping[int, Mapping[str, object]],
    params: Sequence[Mapping[str, object]],
    extractions: Sequence[Mapping[str, object]],
    literals: Sequence[tuple[Sequence[int], str]] | None = None,
    extra_rulesets: Sequence[tuple[str, RimeCompiledRuleset]] | None = None,
    growth: int = ...,
    iter_depth: int = ...,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    verdict_writable_dir: str | None = None,
    verdict_fallback_dirs: Sequence[str] = ...,
) -> NativeMultiExtractDict: ...
def native_algebra_price_traced_region(
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    target: object,
    schedule: str,
    leaves: Mapping[int, Mapping[str, object]],
    params: Sequence[Mapping[str, object]],
    root_name: str | None = None,
    stable: bool = False,
    forbid_derivation_markers: bool = False,
    forms_kind: str | None = None,
    literals: Sequence[tuple[Sequence[int], str]] | None = None,
    expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
    min_kernels: float = 0.0,
) -> NativeTracedPriceDict: ...
def native_algebra_check_equivalences(
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    equations: int,
    depth: int,
    admitted_rulesets: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    leaves: Mapping[int, Mapping[str, object]],
    params: Sequence[Mapping[str, object]],
    literals: Sequence[tuple[Sequence[int], str]] | None = None,
    growth: int = ...,
    iter_depth: int = ...,
    extra_rulesets: Sequence[tuple[str, RimeCompiledRuleset]] | None = None,
) -> list[EquivalenceStatus]: ...
def native_algebra_derive_scan_token(
    coupled: bool,
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    chain_depth: int,
    root_names: Sequence[str],
    sized_hint: int | None = None,
    growth: int = ...,
    iter_depth: int = ...,
) -> NativeScanTokenDict: ...
def native_algebra_derive_scan_chunk(
    corrects: bool,
    values_read: bool,
    apart: int,
    across: bool,
    before: bool,
    erased: bool,
    tokens: int,
    keys: int,
    values: int,
    decay_keys: int,
    readout_stride: int,
    target: object,
    schedule: str,
    precision_names: Sequence[str],
    asks_default: bool,
    dot_arith: tuple[bool, int, int, int] | None,
    nodes: Sequence[tuple[object, ...]],
    seeds: Sequence[tuple[object, ...]],
    roots: Sequence[tuple[str, int]],
    root_depth: int,
    dot_tpu_preset: str | None = None,
    growth: int = ...,
    iter_depth: int = ...,
    checked: bool = False,
    exact_step_budget: int = ...,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    verdict_writable_dir: str | None = None,
    verdict_fallback_dirs: Sequence[str] = ...,
) -> NativeScanChunkDict: ...

class ScheduleGraphDict(TypedDict):
    node_features: Sequence[Sequence[float]]
    edges: NotRequired[Sequence[tuple[int, int]]]
    global_features: NotRequired[Sequence[float]]

_Plan = TypeVar("_Plan")

class PlanningFinalist(TypedDict):
    family: str
    dimensions: list[int]
    tile: list[int]
    launch_count: int

class NodeSiliconProfile:
    sku: str
    spec_clock_mhz: float
    measured_clock_mhz: float
    clock_scale: float
    dram_scale: float
    l2_scale: float
    tensor_scale: float
    launch_gap_seconds: float
    spec_launch_gap_seconds: float
    def __init__(self, data: Mapping[str, object]) -> None: ...
    @staticmethod
    def catalog(sku: str) -> NodeSiliconProfile: ...
    def plan_with_profile(
        self,
        plan: Callable[[], _Plan],
        *,
        oracle: Callable[[list[PlanningFinalist]], Sequence[tuple[int, float, float] | None]] | None = None,
        finalists: int | None = None,
    ) -> _Plan: ...
    @staticmethod
    def from_probe(
        sku: str,
        sm_clock_mhz: float,
        dram_bytes_per_s: float | None = None,
        l2_bytes_per_s: float | None = None,
        tensor16_flops_per_s: float | None = None,
        launch_gap_seconds: float | None = None,
    ) -> NodeSiliconProfile: ...
    @staticmethod
    def is_valid_sm_clock(sku: str, sm_clock_mhz: float) -> bool: ...
    @staticmethod
    def from_validated_probe(
        sku: str,
        *,
        sm_clock_mhz: float | None = None,
        base: NodeSiliconProfile | None = None,
        dram_bytes_per_s: float | None = None,
        l2_bytes_per_s: float | None = None,
        tensor16_flops_per_s: float | None = None,
        launch_gap_seconds: float | None = None,
    ) -> tuple[NodeSiliconProfile, dict[str, str]]: ...
    def to_dict(self) -> dict[str, object]: ...
    @staticmethod
    def from_dict(data: Mapping[str, object]) -> NodeSiliconProfile: ...
    def runtime_multiplier_for_features(self, features: Sequence[float]) -> float: ...
    def adjust_estimate(
        self,
        estimate: ResidualEstimate,
        features: Sequence[float] | None = None,
        launch_count: int = 1,
    ) -> ResidualEstimate: ...

def facts_refine_finalists_with_oracle(
    priors: Sequence[ResidualEstimate | None],
    oracle_timings: Sequence[tuple[int, float, float] | None],
    profile: NodeSiliconProfile | None = None,
    candidate_features: Sequence[Sequence[float] | None] | None = None,
    launch_counts: Sequence[int] | None = None,
    min_prob_best: float = 0.05,
    num_draws: int = 512,
    seed: int = 0,
) -> tuple[list[ResidualEstimate], CandidateSelection]: ...

class GraphScheduleRanker:
    node_dim: int
    global_dim: int
    hidden_dim: int
    max_abs_log_residual: float
    param_count: int
    def __init__(self, data: Mapping[str, object]) -> None: ...
    @staticmethod
    def fit_listwise(
        examples: Sequence[
            tuple[ScheduleGraphDict, float, float]
            | tuple[ScheduleGraphDict, float, float, str | None]
        ],
        hidden_dim: int = 64,
        num_mp_layers: int = 2,
        max_abs_log_residual: float = 1.5,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-4,
        epochs: int = 120,
        listwise_weight: float = 1.0,
        listwise_temperature: float = 0.25,
        seed: int = 0,
    ) -> GraphScheduleRanker: ...
    def predict_log_residual(self, graph: ScheduleGraphDict) -> float: ...
    def rank_candidates(
        self, candidates: Sequence[tuple[ScheduleGraphDict, float]]
    ) -> list[tuple[int, float, float]]: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> GraphScheduleRanker: ...
    def to_dict(self) -> dict[str, object]: ...
    @staticmethod
    def from_dict(data: Mapping[str, object]) -> GraphScheduleRanker: ...

class RematSpanDict(TypedDict):
    storage_group: int
    start: int
    end: int
    bytes: int
    remat_unit: NotRequired[int | None]
    forward_end: NotRequired[int | None]
    recompute_start: NotRequired[int | None]
    stack_group: NotRequired[int | None]
    is_stack_fill: NotRequired[bool]

class RematPeakDict(TypedDict):
    peak_bytes: int
    peak_time: int
    recompute_cost: float

class RematPlanDict(TypedDict):
    drop_units: list[bool]
    peak_bytes: int
    peak_time: int
    baseline_peak_bytes: int
    recompute_cost: float
    solver_calls: int
    certified_optimal: bool

class TensorLifetimeDict(TypedDict):
    tensor: int
    bytes: int
    start: int
    end: int
    forward_end: int
    first_backward_use: int | None
    is_entry_input: bool
    is_residual: bool
    is_pinned_output: bool

class DagLivenessDict(TypedDict):
    lifetimes: list[TensorLifetimeDict]
    peak_bytes: int
    peak_step: int

class ChainRematPlanDict(TypedDict):
    actions: list[tuple[str, int]]
    total_forward_cost: float
    recompute_cost: float
    peak_checkpoints: int

class DagRematPlanDict(TypedDict):
    dropped_tensors: list[int]
    drop_units: list[bool]
    peak_bytes: int
    replayed_peak_bytes: int
    baseline_peak_bytes: int
    recompute_cost: float
    solver_calls: int
    certified_optimal: bool

def remat_evaluate_schedule_peak(
    spans: Sequence[RematSpanDict],
    unit_costs: Sequence[float],
    drop_units: Sequence[bool],
    dependencies: Sequence[tuple[int, int]] = ...,
    unit_scratch: Sequence[tuple[int, int, int] | None] | None = None,
    unit_required_when_dropped: Sequence[Sequence[tuple[int, int, int, int]]] | None = None,
) -> RematPeakDict: ...
def remat_plan_schedule(
    spans: Sequence[RematSpanDict],
    unit_costs: Sequence[float],
    memory_budget_bytes: int,
    dependencies: Sequence[tuple[int, int]] = ...,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    unit_scratch: Sequence[tuple[int, int, int] | None] | None = None,
    unit_required_when_dropped: Sequence[Sequence[tuple[int, int, int, int]]] | None = None,
    verifier_node_budget: int | None = None,
) -> RematPlanDict: ...
def remat_compute_dag_liveness(
    ops: Sequence[tuple[Sequence[int], Sequence[int], bool]],
    tensor_bytes: Sequence[int],
    pinned_outputs: Sequence[int] = ...,
) -> DagLivenessDict: ...
def remat_plan_dag(
    ops: Sequence[tuple[Sequence[int], Sequence[int], bool]],
    tensor_bytes: Sequence[int],
    pinned_outputs: Sequence[int],
    remat_tensor_costs: Sequence[tuple[int, float, int | None]],
    memory_budget_bytes: int,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    verifier_node_budget: int | None = None,
) -> DagRematPlanDict: ...
def remat_replay_dag_peak(
    ops: Sequence[tuple[Sequence[int], Sequence[int], bool]],
    tensor_bytes: Sequence[int],
    pinned_outputs: Sequence[int],
    dropped_tensors: Sequence[int],
    scratch_bytes: Mapping[int, int] | None = None,
) -> int: ...
def remat_plan_chain(
    stage_fwd_costs: Sequence[float],
    max_checkpoints: int,
) -> ChainRematPlanDict: ...

class ShardingSpecDict(TypedDict):
    dims: list[list[str]]
    unreduced: NotRequired[list[str]]
    reduced: NotRequired[list[str]]

class CollectiveOpDict(TypedDict):
    kind: str
    axes: list[str]
    bytes_per_device: int
    scatter_dim: NotRequired[int]
    concat_dim: NotRequired[int]
    split_dim: NotRequired[int]
    gather_dim: NotRequired[int]
    slice_dim: NotRequired[int]
    enabled: NotRequired[bool]

class ReshardPlanDict(TypedDict):
    ops: list[CollectiveOpDict]
    total_comm_bytes_per_device: int

class SingletonGatherRewriteDict(TypedDict):
    out_shape: list[int]
    broadcast_dims: list[int]
    out_sharding: ShardingSpecDict

def sharding_plan_reshard(
    mesh_axes: Sequence[tuple[str, int]],
    global_shape: Sequence[int],
    elem_bytes: int,
    src: ShardingSpecDict,
    dst: ShardingSpecDict,
) -> ReshardPlanDict: ...
def sharding_propagate_dot_general(
    mesh_axes: Sequence[tuple[str, int]],
    lhs_shape: Sequence[int],
    lhs: ShardingSpecDict,
    rhs_shape: Sequence[int],
    rhs: ShardingSpecDict,
    lhs_batch: Sequence[int] = ...,
    rhs_batch: Sequence[int] = ...,
    lhs_contract: Sequence[int] = ...,
    rhs_contract: Sequence[int] = ...,
) -> tuple[list[int], ShardingSpecDict]: ...
def sharding_propagate_elementwise(
    mesh_axes: Sequence[tuple[str, int]],
    op_name: str,
    is_linear: bool,
    operands: Sequence[tuple[Sequence[int], ShardingSpecDict]],
) -> ShardingSpecDict: ...
def sharding_propagate_reduce_sum(
    mesh_axes: Sequence[tuple[str, int]],
    shape: Sequence[int],
    spec: ShardingSpecDict,
    reduce_dims: Sequence[int],
    keep_dims: bool = False,
) -> tuple[list[int], ShardingSpecDict]: ...
def sharding_propagate_broadcast_in_dim(
    mesh_axes: Sequence[tuple[str, int]],
    in_shape: Sequence[int],
    spec: ShardingSpecDict,
    out_shape: Sequence[int],
    broadcast_dims: Sequence[int],
) -> ShardingSpecDict: ...
def sharding_simplify_singleton_gather(
    mesh_axes: Sequence[tuple[str, int]],
    operand_shape: Sequence[int],
    operand_sharding: ShardingSpecDict,
    indexed_axis: int,
    index_shape: Sequence[int],
    index_sharding: ShardingSpecDict | None = None,
    bounds_mode: str = "unknown",
) -> SingletonGatherRewriteDict | None: ...

# Stage 3 (`rime-schedule`) bindings
class ScheduleVerifyPlanDict(TypedDict):
    smem_bytes: int
    peak_tmem_columns: int
    num_outputs: int
    num_operands: int
    remat_barriers_seen: int
    estimated_regs_per_thread: int
    threads_per_block: int
    resident_blocks_per_sm: int
    wave_size: int
    operand_dims: list[list[str]]
    output_dims: list[list[str]]
    operand_shapes: list[list[int]]
    output_shapes: list[list[int]]
    launch_seconds: float | None
    quoted_seconds: float | None
    rank_key: float | None

class DerivedTileDict(TypedDict):
    tile_m: int
    tile_n: int
    tile_k: int
    stages: int
    smem_bytes: int

class ProtocolCheckDict(TypedDict):
    ring_states: int
    tmem_2cta_states: int
    masked_drain_states: int
    gradient_remat_states: int
    multi_consumer_inflight_states: int

def schedule_verify_and_plan(
    schedule: Mapping[str, object],
    target: object,
    per_program_work: object | None = None,
    serial_consumers: int | None = None,
    serial_ahead: float = 0.0,
    family: str | None = None,
) -> ScheduleVerifyPlanDict: ...
def schedule_to_ranker_graph(
    schedule: Mapping[str, object],
    target: object,
) -> ScheduleGraphDict: ...
def schedule_derive_fitting_tile(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    elem_bytes: int,
    min_tile: int,
    target: object,
) -> DerivedTileDict | None: ...
def schedule_model_check_protocols(
    stages: int,
    total_tiles: int,
    consumers: int = 2,
    in_flight: int | None = None,
    masked_tiles: Sequence[int] | None = None,
) -> ProtocolCheckDict: ...
def schedule_role_registers(
    target: object,
    weights: Sequence[float],
    programs: int = 1,
    floor: int | None = None,
) -> list[int]: ...
def schedule_role_split_holds(
    target: object,
    weights: Sequence[float],
    programs: int = 1,
    floor: int | None = None,
) -> bool: ...
def schedule_raised_registers(
    target: object,
    consumers: int,
    programs: int = 1,
    producer: int | None = None,
    joined: Sequence[tuple[float, int]] = ...,
) -> int: ...
def schedule_entry_registers(target: object, warpgroups: int, programs: int = 1) -> int: ...
def schedule_thread_share(target: object, threads: int, programs: int = 1) -> int: ...
def schedule_thread_programs(target: object, threads: int, registers: int) -> int: ...
def schedule_raise_ceiling(target: object) -> int: ...
def schedule_stated_producer(
    target: object,
    registers: int | None,
    warpgroups: int,
    consumers: int,
    programs: int = 1,
) -> int | None: ...
def schedule_moves_registers(
    target: object,
    registers: int | None,
    warpgroups: int,
    consumers: int,
    programs: int = 1,
    needs: Sequence[int] = ...,
) -> bool: ...
def schedule_program_shared(block: int, programs: int, reserved_shared: int = 1024) -> int: ...
def schedule_shared_programs(
    most: int, shared: int, block: int, reserved_shared: int = 1024
) -> int: ...
def schedule_snake_band(
    multiprocessors: int,
    rows: int,
    columns: int,
    column_tiles: int,
    row_tiles: int,
    grouped: bool = False,
    cluster: int = 1,
) -> int: ...
def schedule_copied_rows(columns: int, elem_bytes: int) -> int: ...
def schedule_halved_blocks(width: int, unit: int) -> list[int]: ...
def schedule_tmem_alloc_ncols(columns: int) -> int: ...
def schedule_widest_swizzle_bytes(columns: int, elem_bits: int) -> int: ...
def schedule_allocated_smem(sizes: Sequence[int]) -> int: ...
def schedule_peak_registers(
    carried_words: float, phase_words: Sequence[float], overhead: int
) -> int: ...
def schedule_live_registers_tiles(
    carried: Sequence[tuple[int, int, int]],
    phases: Sequence[Sequence[tuple[int, int, int]]],
    overhead: int,
) -> int: ...
def schedule_dq_strip_width(
    adds_through_shared: bool, operands_in_registers: bool, width: int, elem_bits: int
) -> int: ...
def schedule_register_programs(
    target: object,
    budgets_registers: bool,
    groups: int,
    consumers: int,
    register_step: int,
    need: int,
    producer_regs: int,
    joined: Sequence[tuple[float, int]],
    caps_by_residency: Sequence[int],
    producer_arg: int | None = None,
    joined_needs: Sequence[int] = ...,
    moves: bool | None = None,
) -> int: ...
def schedule_register_allocation(
    registers: int,
    consumers: int,
    producer: int,
    step: int,
    joined: Sequence[tuple[float, int]] = ...,
) -> int: ...
def schedule_address_registers(tiles: Sequence[tuple[int, int, int]]) -> int: ...
def schedule_producers_stepped(
    target: object,
    current_cap: int | None,
    top: int,
    stated_cap: int | None = None,
) -> int | None: ...
def schedule_select_launch_plan(
    target: object,
    block_shared: int,
    reserved_shared: int,
    warpgroups: int,
    has_separate_producer: bool,
    budgets_registers: bool,
    entry_floor: int,
    most_programs: int,
    floor_stages: int,
    stage_shared_bytes: Sequence[int],
    fixed_programs: int | None = None,
) -> tuple[int, int, int] | None: ...
def schedule_swizzle_columns(elem_bits: int, swizzle: int) -> int: ...
def schedule_swizzle_for(elem_bits: int, contractions: Sequence[int]) -> int: ...
def schedule_staged_address(row: int, column_bytes: int, row_bytes: int, swizzle: int) -> int: ...
def schedule_wavefronts(addresses: Sequence[int], width: int) -> int: ...
def schedule_fragment_swizzle(rows: int, columns: int, itemsize: int) -> int: ...

class TpuBufferDict(TypedDict):
    view_id: int
    shape: list[int]
    dtype: str
    logical_dtype: str

class TpuLoweredScheduleDict(TypedDict):
    kernel_name: str
    inputs: list[TpuBufferDict]
    outputs: list[TpuBufferDict]
    input_output_aliases: list[tuple[int, int]]
    mlir_text: str
    mlir_blake3_hex: str
    vmem_bytes: int
    dma_semaphores: int
    mxu_tile: tuple[int, int]
    vreg_tile: tuple[int, int]

def schedule_lower_tpu_mlir(
    schedule: Mapping[str, object],
    target: str,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_flash_attention_fwd(
    name: str,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    tile_q: int,
    tile_kv: int,
    dtype: str,
    target: str,
    scale: float,
    has_mask: bool = False,
    has_bias: bool = False,
    causal_group_x: int = 0,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_flash_attention_bwd(
    name: str,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    tile_q: int,
    tile_kv: int,
    dtype: str,
    target: str,
    scale: float,
    has_mask: bool = False,
    has_bias: bool = False,
    causal_group_x: int = 0,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_bhsd_flash_attention_fwd(
    name: str,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    tile_q: int,
    tile_kv: int,
    dtype: str,
    target: str,
    scale: float,
    out_dtype: str | None = None,
    softcap: float | None = None,
    causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    bias: tuple[int, int, str] | None = None,
    mask: tuple[int, int, str] | None = None,
    sinks: str = "none",
    has_segment_ids: bool = False,
    has_q_start: bool = False,
    causal_group_x: int = 0,
    lse_log2: bool = False,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_bhsd_flash_attention_bwd(
    name: str,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    tile_q: int,
    tile_kv: int,
    dtype: str,
    target: str,
    scale: float,
    out_dtype: str | None = None,
    softcap: float | None = None,
    causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    bias: tuple[int, int, str] | None = None,
    mask: tuple[int, int, str] | None = None,
    sinks: str = "none",
    has_segment_ids: bool = False,
    has_q_start: bool = False,
    causal_group_x: int = 0,
    lse_log2: bool = False,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_row_norm(
    name: str,
    rows: int,
    cols: int,
    tile_rows: int,
    dtype: str,
    target: str,
    eps: float = 1e-6,
    has_weight: bool = True,
    has_residual: bool = False,
    emit_inv_rms: bool = False,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_row_norm_bwd(
    name: str,
    rows: int,
    cols: int,
    tile_rows: int,
    dtype: str,
    target: str,
    has_weight: bool = True,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_chunk_recurrence_fwd(
    name: str,
    seq_len: int,
    dk: int,
    dv: int,
    chunk_size: int,
    dtype: str,
    target: str,
    scale: float = 1.0,
    gated: bool = True,
    has_initial_state: bool = False,
    emit_chunk_states: bool = False,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_chunk_recurrence_bwd(
    name: str,
    seq_len: int,
    dk: int,
    dv: int,
    chunk_size: int,
    dtype: str,
    target: str,
    scale: float = 1.0,
    gated: bool = True,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_grouped_gemm(
    name: str,
    experts: int,
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    dtype: str,
    target: str,
    swizzle_group_x: int = 0,
    transpose_b: bool = False,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_chunk_gdn_fwd(
    name: str,
    batch: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_len: int,
    key_dim: int,
    value_dim: int,
    dtype: str,
    target: str,
    chunk_size: int = 0,
    out_dtype: str | None = None,
    decay: str = "per_head",
    delta_rule: bool = True,
    bthd: bool = False,
    scale: float = 1.0,
    base2: bool = True,
    input_is_cumsum: bool = False,
    has_beta: bool = True,
    has_initial_state: bool = False,
    emit_chunk_states: bool = False,
    has_starts: bool = False,
    epilogue_norm: str | None = None,
    epilogue_eps: float = 1e-6,
    epilogue_has_weight: bool = True,
    prologue_norm: str | None = None,
    prologue_eps: float = 1e-6,
    prologue_has_rope: bool = False,
    ring_stages: int = 0,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_chunk_gdn_bwd(
    name: str,
    batch: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_len: int,
    key_dim: int,
    value_dim: int,
    dtype: str,
    target: str,
    chunk_size: int = 0,
    out_dtype: str | None = None,
    decay: str = "per_head",
    delta_rule: bool = True,
    bthd: bool = False,
    scale: float = 1.0,
    base2: bool = True,
    input_is_cumsum: bool = False,
    has_beta: bool = True,
    has_starts: bool = False,
    ring_stages: int = 0,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_ragged_gmm(
    name: str,
    num_experts: int,
    total_tokens: int,
    k: int,
    n: int,
    dtype: str,
    target: str,
    tile_m: int = 0,
    tile_n: int = 0,
    tile_k: int = 0,
    out_dtype: str | None = None,
    transpose_b: bool = False,
    epilogue_hook: str | None = None,
) -> TpuLoweredScheduleDict: ...
def schedule_lower_tpu_ragged_tgmm(
    name: str,
    num_experts: int,
    total_tokens: int,
    k: int,
    n: int,
    dtype: str,
    target: str,
    tile_m: int = 0,
    tile_n: int = 0,
    tile_k: int = 0,
    out_dtype: str | None = None,
    transpose_b: bool = False,
    epilogue_hook: str | None = None,
) -> TpuLoweredScheduleDict: ...

# Stage 4 (`rime-ptx::codegen`) bindings
class GeneratedKernelDict(TypedDict):
    certified: CertifiedKernel
    symbol: str
    family: str
    ptx_version: tuple[int, int]
    cta_group_size: int
    max_smem_bytes: int
    max_tmem_columns: int
    smem_bytes: int
    tmem_columns: int
    threads_per_block: int
    uses_tma: bool
    param_signature: list[str]
    abi_spec: bytes
    zeroed_ret_indices: list[int]
    required_block: tuple[int, int, int]
    required_cluster: tuple[int, int, int]
    known_defects: list[tuple[str, str]]
    ptx_text: str
    ptx_blake3: str

class ConvScratchDict(TypedDict):
    sums_bytes: int
    slab_bytes: int

class ConvBackwardDict(TypedDict):
    walk: GeneratedKernelDict
    sums: GeneratedKernelDict
    scratch: ConvScratchDict

class WalkLaunchPlanDict(TypedDict):
    stage: str
    operands: list[int]
    results: list[int]
    scratch: list[int]

class WalkLaunchDict(WalkLaunchPlanDict):
    kernel: GeneratedKernelDict

class WalkLayoutDict(TypedDict):
    threads: int
    vec: int
    blocks: int
    tokens: int
    spans: int
    turn: int

class ChannelWalkDict(TypedDict):
    launches: list[WalkLaunchDict]
    scratch: list[int]
    layout: WalkLayoutDict

class ChannelWalkPlanDict(TypedDict):
    admitted: bool
    reason: str | None
    launches: list[WalkLaunchPlanDict]
    scratch: list[int]
    layout: WalkLayoutDict

class TmaPlanDict(TypedDict):
    rank: int
    dtype: str
    global_dim: list[int]
    global_stride_bytes: list[int]
    box_dim: list[int]
    element_stride: list[int]
    inner_subtiles: int
    swizzle: str

class LegalizedIsaDict(TypedDict):
    family: str
    ptx_version: tuple[int, int]
    cta_group_size: int
    max_smem_bytes: int
    max_tmem_columns: int

def codegen_block_scale_tiles(rows: int | None = None, blocks: int | None = None) -> dict[str, Any]:
    """The tiled layout of block scales Blackwell's tensor cores read: the tile's sides (`rows`, `blocks`, `lines`,
    `line_bytes`) and, given an operand's `rows` and `blocks`, its tiled `shape`."""
    ...

def codegen_emit_gemm_ptx(
    symbol: str,
    target_sm: str,
    dtype: str = "bf16",
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 64,
    stages: int = 3,
    cluster_ctas: int = 1,
    allow_nonportable_cluster: bool = False,
    uses_cta_group_2: bool = False,
    uses_pdl: bool = False,
    swizzle: str = "b128",
) -> GeneratedKernelDict: ...
def codegen_emit_attention_ptx(
    symbol: str,
    target_sm: str,
    direction: str = "forward",
    dtype: str = "bf16",
    block_q: int = 128,
    block_kv: int = 64,
    head_dim: int = 128,
    stages: int = 2,
    cluster_ctas: int = 1,
    allow_nonportable_cluster: bool = False,
    uses_cta_group_2: bool = False,
    uses_pdl: bool = False,
    mask: str = "causal",
    window_size: int = 0,
    softcap: bool = False,
    gqa_ratio: int = 1,
    swizzle: str = "b128",
    value_dim: int | None = None,
    layout: str = "bhsd",
    heads: int = 1,
    spans: int | None = None,
    span_ids: bool = False,
    span_bits: bool = False,
    sinks: str | None = None,
    initial: str | None = None,
    values_in_key: bool = False,
    accurate: bool = False,
    dq_only: bool = False,
    bias: str | None = None,
    bias_rows: bool = True,
    bias_heads: bool = True,
    band_width: int = 0,
    band_queries: bool = True,
    band_origin_rows: bool = True,
    bias_grads: bool = False,
    fill: bool = False,
    dropout: float | None = None,
    drop_queries: bool = False,
    drop_keys: bool = False,
    query_scales: bool = False,
    key_scales: bool = False,
    rounds: float | None = None,
    page_size: int = 0,
    head_major_pages: bool = False,
    sources: bool = False,
    cache: bool = False,
    partials: bool = False,
    kv_splits: int = 1,
    packed_heads: int = 1,
    gate: Literal["sigmoid", "silu", "softplus", "softplus2"] | None = None,
    gate_per_head: bool = False,
    gate_dtype: Literal["bf16", "f16", "f32", "tf32"] | None = None,
    output_scale: float = 1.0,
    keeps_ungated: bool = False,
    query_norm_eps: float | None = None,
    rope: Literal["interleaved", "half"] | None = None,
    rotary_dim: int = 0,
    rope_span: Literal["leading", "trailing"] = "leading",
    rope_rows: bool = False,
    prologue_order: Literal["norm_rope", "rope_norm"] = "norm_rope",
    query_rope: bool | None = None,
    key_rope: bool | None = None,
    keeps_prologued: bool = False,
    deterministic: bool = False,
    delta_form: Literal["output", "products"] | None = None,
    precision: Literal["default", "highest"] = "default",
    output_only: bool = False,
    key_id_heads: int | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_reduction_ptx(
    target_sm: str,
    kind: str = "rmsnorm",
    io_dtype: str = "bf16",
    epilogue: str = "plain",
    has_weight: bool = True,
    has_bias: bool = False,
    has_residual: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 256,
    row_width_hint: int = 4096,
) -> GeneratedKernelDict: ...
class RowLaunchPlanDict(TypedDict):
    admitted: bool
    reason: str | None
    threads_per_block: int
    warps_per_block: int
    vec_elems: int
    reduce_scratch_bytes: int
    stage_smem_bytes: int
    total_smem_bytes: int
    min_cta_per_sm: int
    cache_tier: str | None
    persistent_ctas: int | None

def codegen_plan_row_launch(
    target_sm: str,
    io_dtype: str = "bf16",
    width_hint: int = 2560,
    staged_rows_count: int = 1,
    gated: bool = False,
    threads_per_block: int = 0,
    rows: int = 0,
    weight_period: int = 1,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> RowLaunchPlanDict: ...
def codegen_emit_row_norm_ptx(
    target_sm: str,
    kind: str = "rmsnorm",
    io_dtype: str = "bf16",
    backward: bool = False,
    residual: str = "none",
    gate_form: str = "none",
    gate_activation: str = "silu",
    epilogue: str = "plain",
    has_weight: bool = True,
    has_bias: bool = False,
    weight_offset: bool = False,
    after_cast: bool = False,
    inverse_rounded: bool = False,
    weight_first: bool = False,
    weight_period: int = 1,
    inject_group_size: int = 1,
    has_stream_cotangent: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2560,
    out_dtype: str | None = None,
    weight_dtype: str | None = None,
    gate_dtype: str | None = None,
    branch_dtype: str | None = None,
    has_total: bool = False,
    stat_is_inv: bool = False,
    epilogue_hook: str | None = None,
    hook: str | None = None,
    emit_msq: bool = False,
    omit_dx: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_swiglu_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    packed: bool = False,
    backward: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 4096,
    up_dtype: str | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_mhc_collapsed_norm_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    streams: int = 4,
    has_weight: bool = True,
    weight_offset: bool = False,
    after_cast: bool = False,
    backward: bool = False,
    has_read_cotangent: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2560,
    out_dtype: str | None = None,
    weight_dtype: str | None = None,
    weight_first: bool = False,
    inverse_rounded: bool = False,
    formed: str | None = None,
    epilogue_hook: str | None = None,
    hook: str | None = None,
    hook_outs: str | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_mhc_stream_mix_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    kind: str = "memory_blend",
    streams: int = 4,
    backward: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2560,
    branch_dtype: str | None = None,
    emit_squares: bool = False,
    transpose_mix: bool = False,
    emit_param_grads: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_sinkhorn_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    dim: int = 4,
    iters: int = 20,
    backward: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    transpose_output: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_mixed_sources_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    kind: str = "anchored",
    sources: int = 4,
    scaled: bool = True,
    has_known: bool = False,
    has_valid: bool = False,
    shifted: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2560,
    backward: bool = False,
    last_partial: bool = False,
    emit_stream: bool = False,
    table_rows: int = 0,
    want_dweights: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_gated_read_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    ways: int = 4,
    backward: bool = False,
    run_cols: int = 0,
    has_other: bool = False,
    up_dtype: str | None = None,
    out_dtype: str | None = None,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2048,
    hook: str | None = None,
    hook_outs: str | None = None,
    streams_prologue: str | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_block_quantize_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    format: str = "mxfp8",
    transpose: bool = False,
    tiled_scales: bool = False,
    dual_orientation: bool = False,
    tiled_scales_col: bool = False,
    batched: bool = False,
    has_live: bool = False,
    rounded_to: str | None = None,
    dynamic_tensor_scale: bool = False,
    fused_gated_swiglu: bool = False,
    keep_activation: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 128,
    prologue: str | None = None,
    input_parts: int = 1,
    decoded_dtype: str | None = None,
    kept_dtype: str | None = None,
    scale_group_blocks: int = 1,
    slices: Sequence[int] | None = None,
    slice_planes: bool = False,
    per_row_46_mae: bool = False,
    row_width_hint: int = 0,
    ceil_pow2_scale: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_row_map_ptx(
    target_sm: str,
    program: str,
    outputs: str | None = None,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 2560,
) -> GeneratedKernelDict: ...
def codegen_emit_router_ptx(
    target_sm: str,
    top_k: int = 8,
    renormalize: bool = True,
    emit_counts: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 128,
    score_function: str = "softmax",
    has_bias: bool = False,
    bias_in_weights: bool = False,
    expert_groups: int = 1,
    groups_per_token: int = 1,
    group_score: str = "top2",
    excluded_group_score: float | None = None,
    weight_sum_epsilon: float = 0.0,
    weight_sum_min: float = 0.0,
    tokens: int = 1,
) -> GeneratedKernelDict: ...
def codegen_emit_gather_row_ptx(
    target_sm: str,
    io_dtype: str = "bf16",
    kind: str = "gather_sum",
    routes: int = 8,
    has_weights: bool = True,
    has_initial: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 128,
    row_width_hint: int = 2560,
    out_dtype: str | None = None,
) -> GeneratedKernelDict: ...
class XlaAttrSchemaDict(TypedDict):
    name: str
    kind: str
    required: bool
    default: bool | int | float | str | None
    allowed_values: list[str]

class XlaSlotSchemaDict(TypedDict):
    name: str
    optional: bool
    variadic: bool
    guard: str | None

class XlaCompositeEntrySchemaDict(TypedDict):
    name: str
    family: str
    version: int
    attrs: list[XlaAttrSchemaDict]
    operands: list[XlaSlotSchemaDict]
    results: list[XlaSlotSchemaDict]

class XlaCompositeSchemaDict(TypedDict):
    version: int
    abi_version: int
    custom_call_target: str
    dtype_tags: list[str]
    io_dtype_tags: list[str]
    scan_default_threads: int
    scan_items_per_thread: int
    recurrence_dim_quantum: int
    dropout_domain: int
    dropout_threshold_scale: float
    composites: dict[str, XlaCompositeEntrySchemaDict]

def xla_composite_schema() -> XlaCompositeSchemaDict: ...

def xla_composite_output_dims(
    target_sm: str,
    composite_name: str,
    operands: Sequence[tuple[str, Sequence[int]] | object],
    attrs: dict[str, object] | None = None,
    *,
    results: Sequence[tuple[str, Sequence[int]] | object] | None = None,
    composite_version: int = 1,
    has_inplace_accumulator: bool = False,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
    driver_ptx_major: int = 0,
    driver_ptx_minor: int = 0,
) -> list[list[list[list[int]] | None] | None] | None: ...

class XlaCompositePlanDict(TypedDict):
    admitted: bool
    reason: str | None
    plan_digest: str | None
    custom_call_target: str | None
    operand_layouts: list[list[int]]
    result_layouts: list[list[int]]
    output_aliases: list[tuple[int, int]]
    output_dims: list[list[list[list[int]] | None] | None] | None
    splits: int | None
    seconds: float | None

def codegen_plan_xla_composite(
    target_sm: str,
    composite_name: str,
    operands: Sequence[tuple[str, Sequence[int]] | object],
    results: Sequence[tuple[str, Sequence[int]] | object],
    attrs: dict[str, object] | None = None,
    *,
    composite_version: int = 1,
    has_inplace_accumulator: bool = False,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
    driver_ptx_major: int = 0,
    driver_ptx_minor: int = 0,
) -> XlaCompositePlanDict: ...
def codegen_plan_gemm_launch(
    target_sm: str,
    m: int,
    n: int,
    k: int,
    *,
    kind: str = "dense",
    dtype: str = "bf16",
    output_dtype: str = "bf16",
    epilogue: str = "plain",
    scale_mode: str = "none",
    gather_mode: str = "none",
    groups: int = 1,
    accumulate: bool = False,
    tiled_scales: bool = False,
    persistent: bool = True,
    uses_pdl: bool = False,
    uses_clc: bool = False,
    accurate: bool = False,
    requested_tile_m: int = 0,
    requested_tile_n: int = 0,
    requested_tile_k: int = 0,
    requested_stages: int = 0,
    b_layout: str = "nk",
    allow_split_k: bool = False,
    requested_splits: int = 0,
    input_tiled_scales: bool = False,
    round_pre_act: bool = False,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> dict[str, object]: ...
def codegen_emit_stage4_gemm_ptx(
    target_sm: str,
    m: int,
    n: int,
    k: int,
    *,
    dtype: str = "bf16",
    output_dtype: str = "bf16",
    epilogue: str = "plain",
    scale_mode: str = "none",
    accumulate: bool = False,
    tiled_scales: bool = False,
    persistent: bool = True,
    uses_pdl: bool = False,
    uses_clc: bool = False,
    accurate: bool = False,
    requested_tile_m: int = 0,
    requested_tile_n: int = 0,
    requested_tile_k: int = 0,
    requested_stages: int = 0,
    b_layout: str = "nk",
    has_a_tensor_scale: bool = False,
    has_b_tensor_scale: bool = False,
    has_b_column_scales: bool = False,
    has_out_tensor_scale_buf: bool = False,
    allow_split_k: bool = False,
    requested_splits: int = 0,
    input_tiled_scales: bool = False,
    round_pre_act: bool = False,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_grouped_gmm_ptx(
    target_sm: str,
    m: int,
    n: int,
    k: int,
    groups: int,
    *,
    dtype: str = "bf16",
    output_dtype: str = "bf16",
    epilogue: str = "plain",
    scale_mode: str = "none",
    gathered_rows: bool = False,
    accumulate: bool = False,
    uses_pdl: bool = False,
    accurate: bool = False,
    b_layout: str = "nk",
    has_a_tensor_scale: bool = False,
    has_b_tensor_scale: bool = False,
    has_b_column_scales: bool = False,
    input_tiled_scales: bool = False,
    round_pre_act: bool = False,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_grouped_tgmm_ptx(
    target_sm: str,
    m: int,
    n: int,
    k: int,
    groups: int,
    *,
    dtype: str = "bf16",
    output_dtype: str = "f32",
    scale_mode: str = "none",
    gathered_rows: bool = False,
    gathered_steps: bool = False,
    accumulate: bool = False,
    uses_pdl: bool = False,
    accurate: bool = False,
    has_a_tensor_scale: bool = False,
    has_b_tensor_scale: bool = False,
    has_b_column_scales: bool = False,
    input_tiled_scales: bool = False,
    allow_split_k: bool = False,
    requested_splits: int = 0,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_splitk_gemv_ptx(
    target_sm: str,
    m: int,
    n: int,
    k: int,
    *,
    io_dtype: str = "bf16",
    output_dtype: str = "bf16",
    epilogue: str = "plain",
    scale_mode: str = "none",
    groups: int = 1,
    routed: bool = False,
    merge: bool = False,
    round_pre_act: bool = False,
    accumulate: bool = False,
    uses_pdl: bool = False,
    accurate: bool = False,
    requested_tile_k: int = 0,
    requested_splits: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_linear_ce_ptx(
    target_sm: str,
    m: int,
    v: int,
    k: int,
    *,
    dtype: str = "bf16",
    has_bias: bool = False,
    round_logits: bool = False,
    emit_best: bool = False,
    keep_oob_logsumexp: bool = False,
    merge: bool = False,
    uses_pdl: bool = False,
    accurate: bool = False,
    requested_tile_m: int = 0,
    requested_tile_n: int = 0,
    requested_tile_k: int = 0,
) -> GeneratedKernelDict: ...
class AttentionLaunchPlanDict(TypedDict):
    admitted: bool
    reason: str | None
    family: str | None
    block_q: int
    block_kv: int
    head_dim: int
    value_dim: int
    gqa_ratio: int
    gqa_packed_q: bool
    gqa_group_tile: int
    uses_tensor_core: bool
    stages: int
    threads_per_block: int
    smem_bytes: int
    tmem_columns: int
    kv_splits: int
    page_size: int
    swizzle: str | None

def codegen_plan_attention_launch(
    target_sm: str,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    value_dim: int = 0,
    kind: str = "decode_split",
    dtype: str = "bf16",
    page_size: int = 0,
    mask: str = "causal",
    window_size: int = 0,
    softcap: bool = False,
    has_sinks: bool = False,
    has_doc_ids: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    requested_block_q: int = 0,
    requested_block_kv: int = 0,
    requested_stages: int = 0,
    requested_splits: int = 0,
    keeps_probabilities: bool = False,
    values_in_key: bool = False,
    dq_only: bool = False,
    delta_form: str | None = None,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> AttentionLaunchPlanDict: ...
def codegen_emit_flash_decode_ptx(
    target_sm: str,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    value_dim: int = 0,
    merge: bool = False,
    direct: bool = False,
    io_dtype: str = "bf16",
    page_size: int = 0,
    kv_head_major_pages: bool = False,
    mask: str = "causal",
    window_size: int = 0,
    softcap: bool = False,
    has_sinks: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    requested_block_kv: int = 0,
    requested_splits: int = 0,
) -> GeneratedKernelDict: ...
class RecurrenceLaunchPlanDict(TypedDict):
    admitted: bool
    reason: str | None
    family: str | None
    chunk_size: int
    key_dim: int
    key_block: int
    value_block: int
    conv_width: int
    stages: int
    threads_per_block: int
    smem_bytes: int
    tmem_columns: int
    swizzle: str | None
    v_swizzle: str | None
    k_outer_box: int
    v_outer_box: int

def codegen_plan_recurrence_launch(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    kind: str = "chunk_intra",
    dtype: str = "bf16",
    decay: str | None = None,
    delta_rule: bool | None = None,
    conv_width: int = 0,
    has_skip: bool = False,
    has_state_in: bool | None = None,
    has_state_out: bool | None = None,
    has_silu: bool = False,
    has_bias: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    requested_chunk_size: int = 0,
    requested_value_block: int = 0,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> RecurrenceLaunchPlanDict: ...
def codegen_emit_recurrence_step_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    backward: bool = False,
    io_dtype: str = "bf16",
    decay: str = "per_head",
    delta_rule: bool = True,
    has_skip: bool = False,
    has_active: bool = False,
    has_state_in: bool = True,
    has_state_out: bool | None = None,
    accurate: bool = False,
    uses_pdl: bool = False,
) -> GeneratedKernelDict: ...
class RecurrenceStepStagedPlanDict(TypedDict):
    admitted: bool
    reason: str | None

def codegen_plan_recurrence_step_staged(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    key_heads: int = 0,
    io_dtype: str = "bf16",
    state_dtype: str = "bf16",
    hist_dtype: str = "bf16",
    taps_dtype: str | None = None,
    cbias_dtype: str | None = None,
    out_weight_dtype: str | None = None,
    decay: str = "per_head",
    delta_rule: bool = True,
    conv_width: int = 0,
    conv_order: str = "vqk",
    has_silu: bool = False,
    has_bias: bool = False,
    has_skip: bool = False,
    has_active: bool = False,
    qk_l2norm: bool = False,
    q_scale: float = 1.0,
    has_gated_rmsnorm: bool = False,
    gate_first: bool = False,
    norm_eps: float = 1e-6,
    norm_round_in: bool = False,
    stochastic_bf16_state: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    last_only: bool = False,
    has_output: bool = True,
    out_dtype: str | None = None,
    has_write_gate: bool = False,
    readout: str = "after",
    has_own: bool = False,
    gate_activation: str = "silu",
    norm_rounded: bool = False,
    gates: str = "given",
    gate_bound: float | None = None,
    gate_limit_lo: float | None = None,
    gate_limit_hi: float | None = None,
    write_step: bool = False,
    gate_dtype: str | None = None,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
) -> RecurrenceStepStagedPlanDict: ...
def codegen_emit_recurrence_step_staged_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    key_heads: int = 0,
    io_dtype: str = "bf16",
    state_dtype: str = "bf16",
    hist_dtype: str = "bf16",
    taps_dtype: str | None = None,
    cbias_dtype: str | None = None,
    out_weight_dtype: str | None = None,
    decay: str = "per_head",
    delta_rule: bool = True,
    conv_width: int = 0,
    conv_order: str = "vqk",
    has_silu: bool = False,
    has_bias: bool = False,
    has_skip: bool = False,
    has_active: bool = False,
    qk_l2norm: bool = False,
    q_scale: float = 1.0,
    has_gated_rmsnorm: bool = False,
    gate_first: bool = False,
    norm_eps: float = 1e-6,
    norm_round_in: bool = False,
    stochastic_bf16_state: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    last_only: bool = False,
    has_output: bool = True,
    out_dtype: str | None = None,
    has_write_gate: bool = False,
    readout: str = "after",
    has_own: bool = False,
    gate_activation: str = "silu",
    norm_rounded: bool = False,
    gates: str = "given",
    gate_bound: float | None = None,
    gate_limit_lo: float | None = None,
    gate_limit_hi: float | None = None,
    write_step: bool = False,
    gate_dtype: str | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_recurrence_step_pool_ptx(
    target_sm: str,
    batch: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    io_dtype: str = "bf16",
    decay: str = "per_head",
    delta_rule: bool = True,
    has_skip: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_recurrence_chunk_bwd_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    stage: str = "wy_key",
    io_dtype: str = "bf16",
    decay: str = "per_head",
    delta_rule: bool = True,
    has_state_out: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    requested_chunk_size: int = 0,
    requested_value_block: int = 0,
    key_heads: int | None = None,
    chunks: int = 0,
    slots_given: int = 0,
    slots_held: int = 0,
    slots_entries: int = 0,
    slots_turns: int = 0,
    score_tape: bool = False,
    key_tape: bool = False,
    query_tape: bool = False,
    wide: bool = False,
    step_decay: bool = False,
    whole: bool = False,
    step_exponents: bool = False,
    gated: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_recurrence_chunk_fwd_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    stage: str = "wu",
    io_dtype: str = "bf16",
    decay: str = "per_head",
    has_state_in: bool = False,
    has_state_out: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    requested_chunk_size: int = 0,
    requested_value_block: int = 0,
    key_heads: int | None = None,
    chunks: int = 0,
    reads: bool = False,
    slots_given: int = 0,
    slots_held: int = 0,
    slots_entries: int = 0,
    slots_turns: int = 0,
    independent: bool = False,
    token_tape: bool = False,
    score_tape: bool = False,
    key_tape: bool = False,
    query_tape: bool = False,
    tapes_only: bool = False,
    step_decay: bool = False,
    whole: bool = False,
    step_exponents: bool = False,
    delta_rule: bool = True,
    gated: bool = False,
) -> GeneratedKernelDict: ...
def codegen_emit_row_chain_ptx(
    target_sm: str,
    *,
    io_dtype: str = "bf16",
    out_dtype: str | None = None,
    reduce: str = "none",
    has_weight: bool | None = None,
    has_bias: bool = False,
    weight_offset: bool = False,
    num_sides: int = 0,
    num_aux_outs: int = 0,
    eps: float = 1e-6,
    accurate: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
    row_width_hint: int = 1024,
    pre_ops: Sequence[str | Mapping[str, object]] | None = None,
    post_ops: Sequence[str | Mapping[str, object]] | None = None,
) -> GeneratedKernelDict: ...
def codegen_emit_top_k_mask_ptx(
    target_sm: str,
    top_k: int,
    *,
    io_dtype: str = "bf16",
    emit_indices: bool = False,
    emit_values: bool = False,
    has_keep: bool = False,
    mask_output: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_chunked_prefix_scan_ptx(
    target_sm: str,
    *,
    op: str = "add",
    exclusive: bool = False,
    reverse: bool = False,
    emit_chunk_totals: bool = False,
    has_carry_in: bool = False,
    uses_pdl: bool = False,
    threads_per_block: int = 0,
) -> GeneratedKernelDict: ...
def codegen_emit_depthwise_conv1d_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    channels: int,
    conv_width: int,
    *,
    io_dtype: str = "bf16",
    has_bias: bool = True,
    has_silu: bool = True,
    has_state_in: bool = False,
    has_state_out: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    pieces: list[tuple[int, int, str]] | None = None,
    has_valid: bool = False,
    has_documents: bool = False,
    norm_eps: float = 1e-6,
    taps_dtype: str = "f32",
    bias_dtype: str = "f32",
) -> GeneratedKernelDict: ...
def codegen_emit_depthwise_conv1d_bwd_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    channels: int,
    conv_width: int,
    *,
    io_dtype: str = "bf16",
    has_bias: bool = True,
    has_silu: bool = True,
    has_state_in: bool = False,
    has_state_out: bool = False,
    accurate: bool = False,
    uses_pdl: bool = False,
    pieces: list[tuple[int, int, str]] | None = None,
    has_valid: bool = False,
    has_documents: bool = False,
    norm_eps: float = 1e-6,
    taps_dtype: str = "f32",
    bias_dtype: str = "f32",
) -> ConvBackwardDict: ...
def codegen_emit_diagonal_scan_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    channels: int,
    *,
    io_dtype: str = "bf16",
    gate_dtype: str | None = None,
    gate_group: int = 1,
    has_starts: bool = False,
    backward: bool = False,
    uses_pdl: bool = False,
    span_tokens: int = 0,
    sm_count: int = 0,
) -> ChannelWalkDict: ...
def codegen_emit_selective_scan_ptx(
    target_sm: str,
    batch: int,
    seq_len: int,
    channels: int,
    states: int,
    *,
    io_dtype: str = "bf16",
    gate_dtype: str | None = None,
    rows_dtype: str | None = None,
    biased: bool = False,
    has_starts: bool = False,
    backward: bool = False,
    uses_pdl: bool = False,
    span_tokens: int = 0,
    sm_count: int = 0,
    slots_given: int = 0,
    slots_held: int = 0,
) -> ChannelWalkDict: ...
def codegen_plan_channel_walk(
    target_sm: str,
    batch: int,
    seq_len: int,
    channels: int,
    *,
    states: int = 0,
    wkv4: bool = False,
    io_dtype: str = "bf16",
    gate_dtype: str | None = None,
    rows_dtype: str | None = None,
    gate_group: int = 1,
    biased: bool = False,
    has_starts: bool = False,
    backward: bool = False,
    uses_pdl: bool = False,
    span_tokens: int = 0,
    sm_count: int = 0,
    smem_per_block_optin: int = 0,
    slots_given: int = 0,
    slots_held: int = 0,
) -> ChannelWalkPlanDict: ...
def codegen_derive_tma_2d(
    rows: int,
    cols: int,
    row_major: bool,
    tile_rows: int,
    tile_cols: int,
    dtype: str,
    target_sm: str,
    swizzle: str | None = None,
) -> TmaPlanDict: ...
def codegen_derive_tma_3d(
    batch_heads: int,
    seq: int,
    dim: int,
    tile_seq: int,
    tile_dim: int,
    dtype: str,
    target_sm: str,
    swizzle: str | None = None,
) -> TmaPlanDict: ...
def codegen_legalize_nvidia(
    target_sm: str,
    mma_dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    smem_bytes: int,
    tmem_columns: int,
    threads_per_block: int,
    cluster_ctas: int = 1,
    allow_nonportable_cluster: bool = False,
    uses_tma: bool = False,
    uses_mma: bool = True,
    uses_cta_group_2: bool = False,
    uses_clc: bool = False,
    uses_pdl: bool = False,
) -> LegalizedIsaDict: ...
def codegen_encode_param_bindings(bindings: Sequence[Mapping[str, object]]) -> str: ...
def codegen_encode_buffer_contracts(
    args: Sequence[Mapping[str, object]],
    rets: Sequence[Mapping[str, object]],
) -> str: ...
def codegen_validate_generated_ptx(
    ptx_text: str,
    symbol: str,
    abi_spec: bytes,
) -> tuple[str, list[str], tuple[int, int, int], tuple[int, int, int], int]: ...
def codegen_validate_stage4_launch(
    abi_spec: bytes,
    bindings: Sequence[Mapping[str, object]],
    target_sm: str,
    args: Sequence[Mapping[str, object]],
    rets: Sequence[Mapping[str, object]],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    cluster: tuple[int, int, int],
    smem_bytes: int,
    aliases: Sequence[tuple[int, int]] | None = None,
) -> None: ...
