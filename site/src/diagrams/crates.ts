// The workspace's crates and what each links (the [dependencies] of rust/crates/*/Cargo.toml).
import type { State } from './live';

interface Crate {
	name: string;
	safe: boolean;
	/** Percent across and the row, from the crates nothing depends under. */
	x: number;
	row: number;
	uses: string[];
	does: string;
}
export const CRATES: Crate[] = [
	{ name: 'cute', safe: true, x: 14, row: 0, uses: [], does: 'layouts, swizzles, storage' },
	{ name: 'facts', safe: true, x: 40, row: 0, uses: [], does: 'targets, rates, prices' },
	{ name: 'fs', safe: false, x: 84, row: 0, uses: [], does: 'no-follow file I/O, atomic publication' },
	{ name: 'schedule', safe: true, x: 14, row: 1, uses: ['cute', 'facts'], does: 'KernelSchedule, TiledProgram, rings' },
	{ name: 'canon', safe: true, x: 40, row: 1, uses: ['facts'], does: 'graph identity, three keys' },
	{ name: 'mosaic-tpu', safe: true, x: 13, row: 2, uses: ['cute', 'facts', 'schedule'], does: 'Mosaic MLIR for TPUs' },
	{ name: 'ptx', safe: true, x: 33, row: 2, uses: ['cute', 'facts', 'fs', 'schedule'], does: 'PTX, its optimizer and its audits' },
	{ name: 'algebra', safe: true, x: 53, row: 2, uses: ['canon', 'facts', 'fs'], does: 'e-graph, extraction, certificates' },
	{ name: 'graph', safe: true, x: 14, row: 3, uses: [], does: 'step order, workspaces, rank order' },
	{ name: 'fusion', safe: true, x: 40, row: 3, uses: ['algebra', 'facts', 'ptx', 'schedule'], does: 'what fuses, in HLO and StableHLO' },
	{ name: 'ffi', safe: false, x: 70, row: 3, uses: ['canon', 'facts', 'fs', 'ptx'], does: 'XLA FFI, kernel bundles' },
	{ name: 'highs', safe: false, x: 90, row: 3, uses: ['algebra'], does: 'the HiGHS solver, its answers checked' },
	{ name: 'runtime', safe: false, x: 67, row: 4, uses: ['facts', 'ffi', 'graph', 'ptx'], does: 'CUDA graphs, launches, NCCL' },
	{ name: 'xla', safe: false, x: 90, row: 4, uses: ['algebra', 'canon', 'facts', 'fs', 'fusion', 'highs', 'ptx', 'schedule'], does: 'librime_xla.so, Stage 5' },
	{ name: 'pjrt', safe: false, x: 84, row: 5, uses: ['algebra', 'canon', 'cute', 'facts', 'fusion', 'graph', 'ptx', 'xla'], does: 'the StableHLO compiler behind PJRT' },
	{ name: 'pjrt-host', safe: false, x: 12, row: 6, uses: ['pjrt'], does: 'the reference plugin, on a CPU' },
	{ name: 'pjrt-client', safe: false, x: 38, row: 6, uses: ['pjrt'], does: 'a C client that checks the ABI' },
	{ name: 'pjrt-cuda', safe: false, x: 66, row: 6, uses: ['pjrt', 'runtime', 'xla'], does: 'rime_cuda, Stage 6' },
	{ name: 'py', safe: false, x: 93, row: 6, uses: ['algebra', 'canon', 'facts', 'ffi', 'highs', 'mosaic-tpu', 'pjrt', 'ptx', 'schedule', 'xla'], does: 'the _rime Python module' },
];
const ROWS = 7;
const index = new Map(CRATES.map(({ name }, i) => [name, i]));
/** Everything a crate links, through any number of steps. */
function reach(at: number, seen = new Set<number>()): Set<number> {
	for (const name of CRATES[at].uses) {
		const next = index.get(name)!;
		if (!seen.has(next)) reach(next, seen.add(next));
	}
	return seen;
}
const y = (row: number) => 100 - (100 * (row + 0.5)) / ROWS;
export const START: State = { crate: index.get('ptx')! };

export function view({ crate }: State): string {
	const all = reach(crate);
	const direct = new Set(CRATES[crate].uses.map((name) => index.get(name)!));
	const wires = CRATES.flatMap(({ uses, x, row }, from) => uses.map((name) => {
		const to = index.get(name)!;
		const low = CRATES[to];
		const [y1, y2] = [y(row), y(low.row)];
		const kind = from === crate ? 'direct' : all.has(from) ? 'through' : '';
		return `<path class="${kind}" d="M${x} ${y1}C${x} ${(y1 + y2) / 2} ${low.x} ${(y1 + y2) / 2} ${low.x} ${y2}"/>`;
	})).join('');
	const buttons = CRATES.map(({ name, safe, x, row }, i) => `<button type="button" data-pick="crate" value="${i}" aria-pressed="${i === crate}" class="${safe ? 'safe' : 'edge'} ${direct.has(i) ? 'direct' : all.has(i) ? 'through' : i === crate ? 'self' : ''}" style="left: ${x}%; top: ${y(row)}%">${name}</button>`).join('');
	const { name, safe, does } = CRATES[crate];
	const outside = [...all].filter((i) => !CRATES[i].safe).map((i) => `rime-${CRATES[i].name}`);
	return `<div class="map"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${wires}</svg>${buttons}</div>
		<p class="box ${safe ? 'ice' : 'amber'} about"><b class="mono">rime-${name}</b><span>${does}</span><small>${safe ? '#![forbid(unsafe_code)]' : 'audited boundary'}, links ${all.size ? `${all.size} of the workspace's crates` : 'no other crate here'}${outside.length ? `, ${outside.join(', ')} at the boundary` : ''}</small></p>`;
}
