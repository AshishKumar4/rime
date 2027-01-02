// The DynamicWorkHeader a step is patched through: its first three cache lines word by word
// (rime-schedule's dynamic_work), and what a batch writes there.

/** CTAs a persistent kernel launches, one for each SM of an H100. */
export const CTAS = 132;
/** Tokens a tile covers in the kernel drawn. */
export const TILE = 512;

/** Each line's 4-byte words; a pointer takes two, and an empty name is reserved. */
export const LINES = [
	{ who: 'the host writes', words: ['version', 'flags', 'step_seq', 'step_seq', 'active_rows', 'num_tiles_x', 'num_tiles_y', 'num_tiles_z', 'decode_steps', 'loop_passes', 'early_exit_mask', 'branch_selector', 'moe_active_tokens', 'moe_active_experts', 'kv_active_slots', ''] },
	{ who: 'the GPU writes', words: ['decode_iter', 'loop_iter', 'early_exit_flag', ...Array<string>(13).fill('')] },
	{ who: 'side tables', words: ['row_kv_table', 'row_kv_table', 'row_kv_capacity', '', 'stage_tiles_table', 'stage_tiles_table', 'stage_tiles_capacity', '', 'aux_table', 'aux_table', 'aux_capacity', '', '', '', '', ''] },
];

export interface Step {
	batch: number;
	sequence: number;
	decode: number;
	branch: number;
}
export const STEP: Step = { batch: 12, sequence: 3584, decode: 16, branch: 1 };

/** The words a step writes. */
export const patch = ({ batch, sequence, decode, branch }: Step): Record<string, number> => ({
	active_rows: batch,
	num_tiles_x: Math.ceil((batch * sequence) / TILE),
	decode_steps: decode,
	branch_selector: branch,
});
