// One computation built in three orders, and the three keys it goes by. Digests here are a
// 64-bit FNV-1a, enough to see which key moves when.
import type { State } from './live';

/** y = relu(x · W + b): each node's kind and what it reads. */
const GRAPH = [
	{ id: 'x', kind: 'x : bf16[4096, 4096]', reads: [], at: [12, 84] },
	{ id: 'W', kind: 'W : bf16[4096, 4096]', reads: [], at: [45, 84] },
	{ id: 'b', kind: 'b : bf16[4096]', reads: [], at: [82, 84] },
	{ id: 'dot', kind: 'dot', reads: ['x', 'W'], at: [28, 58] },
	{ id: 'add', kind: 'add', reads: ['dot', 'b'], at: [55, 34] },
	{ id: 'relu', kind: 'relu', reads: ['add'], at: [55, 10] },
];
const ORDERS = [['x', 'W', 'dot', 'b', 'add', 'relu'], ['b', 'W', 'x', 'dot', 'add', 'relu'], ['W', 'x', 'dot', 'b', 'add', 'relu']];
export const BUILDS = ['Built by A', 'Built by B', 'Built by C'];
export const TARGETS = ['sm_90a', 'sm_100a', 'sm_103a'];
export const ASSEMBLERS = ['ptxas 13.2', 'ptxas 13.4'];
export const START: State = { build: 0, target: 1, assembler: 0, loads: 3 };

function digest(text: string): string {
	let hash = 0xcbf29ce484222325n;
	for (const code of new TextEncoder().encode(text)) hash = ((hash ^ BigInt(code)) * 0x100000001b3n) & 0xffffffffffffffffn;
	return hash.toString(16).padStart(16, '0');
}
/** A node's tag: its kind and its children's tags, never where it was allocated. */
const tag = (id: string): string => {
	const { kind, reads } = GRAPH.find((node) => node.id === id)!;
	return digest(`${kind}(${reads.map(tag).join(',')})`);
};
const SEMANTIC = tag('relu');

export function view({ build, target, assembler, loads }: State): string {
	const order = ORDERS[build];
	const naive = digest(order.map((id) => { const { kind, reads } = GRAPH.find((node) => node.id === id)!; return `${kind}[${reads.map((read) => order.indexOf(read)).join(',')}]`; }).join(';'));
	const artifact = digest([SEMANTIC, TARGETS[target], `facts ${TARGETS[target]}`, ASSEMBLERS[assembler]].join('|'));
	const key = (value: string) => `${value.slice(0, 4)} ${value.slice(4, 8)} ${value.slice(8, 12)} ${value.slice(12)}`;
	const bars = (value: string) => `<span class="bars" aria-hidden="true">${[...value].map((digit) => `<i style="height: ${20 + (80 * parseInt(digit, 16)) / 15}%"></i>`).join('')}</span>`;
	const wires = GRAPH.flatMap(({ at: [x1, y1], reads }) => reads.map((read) => {
		const [x2, y2] = GRAPH.find((node) => node.id === read)!.at;
		return `<path class="wire" d="M${x2} ${y2}L${x1} ${y1}"/>`;
	})).join('');
	const nodes = GRAPH.map(({ id, at: [x, y] }) => `<span class="node" style="left: ${x}%; top: ${y}%"><b>${id}</b><small class="num">#${order.indexOf(id)}</small></span>`).join('');
	return `<div class="graph"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${wires}</svg>${nodes}</div>
		<ol class="keys">
			<li class="ice"><p><b class="mono">SemanticKey</b><span>what the graph computes</span></p>${bars(SEMANTIC)}<code class="mono">${key(SEMANTIC)}</code></li>
			<li class="violet"><p><b class="mono">TargetArtifactKey</b><span>that, on ${TARGETS[target]}, with its facts and ${ASSEMBLERS[assembler]}</span></p>${bars(artifact)}<code class="mono">${key(artifact)}</code></li>
			<li class="amber"><p><b class="mono">LocalExecKey</b><span>load ${loads} in this process, never written to disk</span></p><strong class="num">#${loads}</strong></li>
			<li class="naive"><p><b>a hash of nodes as allocated</b><span>moves with the builder, so equal graphs miss</span></p>${bars(naive)}<code class="mono">${key(naive)}</code></li>
		</ol>`;
}
