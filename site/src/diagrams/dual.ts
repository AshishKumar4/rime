// A small extraction as its MILP rows, and one leaf of its certificate worked through: reduced
// costs, the Lagrangian bound, and the incumbent it has to reach
// (rime-algebra's build_milp_base and validate::optimal::bound_holds).
import type { State } from './live';

/** Six nodes in three classes: what each costs and the class it reads. */
const NODES = [
	{ of: 'r', cost: 3, reads: 'c' }, { of: 'r', cost: 10, reads: '' },
	{ of: 'c', cost: 5, reads: 'd' }, { of: 'c', cost: 6, reads: '' },
	{ of: 'd', cost: 2, reads: '' }, { of: 'd', cost: 0, reads: 'c' },
];
const members = (of: string) => NODES.flatMap((node, n) => (node.of === of ? [n] : []));
const readers = (of: string) => NODES.flatMap((node, n) => (node.reads === of ? [n] : []));
const CYCLIC = ['c', 'd'];
const BIG = CYCLIC.length + 1;
type Row = { family: number; name: string; y: Record<number, number>; o?: Record<string, number>; bound: string };
const sum = (...parts: [number[], number][]): Record<number, number> => Object.fromEntries(parts.flatMap(([nodes, by]) => nodes.map((n) => [n, by])));
export const ROWS: Row[] = [
	{ family: 0, name: 'r', y: sum([members('r'), 1]), bound: '= 1' },
	...CYCLIC.map((of) => ({ family: 1, name: of, y: sum([members(of), 1]), bound: '≤ 1' })),
	...NODES.flatMap(({ reads }, n) => (reads ? [{ family: 2, name: `n${n} → ${reads}`, y: sum([members(reads), 1], [[n], -1]), bound: '≥ 0' }] : [])),
	...CYCLIC.map((of) => ({ family: 3, name: of, y: sum([readers(of), 1], [members(of), -1]), bound: '≥ 0' })),
	...NODES.flatMap(({ of, reads }, n) => (CYCLIC.includes(of) && reads ? [{ family: 4, name: `n${n}`, y: { [n]: -BIG }, o: { [of]: 1, [reads]: -1 }, bound: `≥ ${1 - BIG}` }] : [])),
];
export const FAMILIES = ['root', 'at most one', 'child chosen', 'parent chosen', 'no cycle'];

/** The rows a leaf weighs, each as a · y ≤ b. */
const CITED = [
	{ name: 'Root', a: sum([members('r'), -1]), b: -1 },
	{ name: 'Closure n0 → c', a: sum([[0], 1], [members('c'), -1]), b: 0 },
	{ name: 'Closure n2 → d', a: sum([[2], 1], [members('d'), -1]), b: 0 },
	{ name: 'Cycle n2, n5', a: sum([[2, 5], 1]), b: 1 },
];
export const LEAVES = [
	{ name: 'n2 untaken', fixed: false, duals: [9, 6, 0, 0] },
	{ name: 'n2 taken', fixed: true, duals: [9, 6, 2, 2] },
];
const SPLIT = 2;
/** The choice to beat: n0 and n3. */
const CHOSEN = [0, 3];
const VALUE = CHOSEN.reduce((total, n) => total + NODES[n].cost, 0);
export const START: State = { leaf: 1, weight: 100 };

function bound(leaf: number, weight: number) {
	const { fixed, duals } = LEAVES[leaf];
	const weights = duals.map((dual) => (dual * weight) / 100);
	const reduced = NODES.map(({ cost }, n) => cost + CITED.reduce((total, { a }, r) => total + weights[r] * (a[n] ?? 0), 0));
	const fixing = (n: number) => (n !== SPLIT ? 'free' : fixed ? 'taken' : 'untaken');
	const lb = reduced.reduce((total, cost, n) => total + (fixing(n) === 'taken' ? cost : fixing(n) === 'free' ? Math.min(0, cost) : 0), -CITED.reduce((total, { b }, r) => total + weights[r] * b, 0));
	return { weights, reduced, fixing, lb };
}
const tidy = (value: number) => String(Number(value.toFixed(2))).replace('-', '−');

export function view({ leaf, weight }: State): string {
	const { weights, reduced, fixing, lb } = bound(leaf, weight);
	const holds = lb >= VALUE - 1e-9;
	const curve = Array.from({ length: 61 }, (_, i) => bound(leaf, i * 2.5).lb);
	const [low, high] = [-4, 12];
	const y = (value: number) => (100 * (high - value)) / (high - low);
	return `<div class="worked">
			<dl class="facts mono">${CITED.map(({ name, b }, r) => `<div class="${weights[r] ? '' : 'none'}"><dt>λ ${name}, b = ${tidy(b)}</dt><dd>${tidy(weights[r])}</dd></div>`).join('')}</dl>
			<div class="costs num">${reduced.map((cost, n) => `<div class="${fixing(n)} ${cost < 0 && fixing(n) === 'free' ? 'pays' : ''}"><b>n${n}</b><small>${NODES[n].cost}</small><span>${fixing(n) === 'untaken' ? 'out' : tidy(cost)}</span></div>`).join('')}</div>
			<div class="plot"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="reach" d="M0 ${y(VALUE)}H100"/><path class="bound" d="M${curve.map((value, i) => `${((100 * i) / 60).toFixed(2)} ${y(value).toFixed(2)}`).join('L')}"/></svg><i class="dot ${holds ? 'ice' : 'coral'}" style="--x: ${weight / 1.5}%; --y: ${y(lb)}%"></i><span class="tag amber" style="--x: 0.5rem; --y: calc(${y(VALUE)}% - 1.5rem)">incumbent, n0 + n3 = ${VALUE}</span></div>
			<p class="box ${holds ? 'ice' : 'coral'} says num"><b>lb = ${tidy(lb)} ${holds ? '≥' : '<'} ${VALUE}</b><span>${holds ? 'the leaf closes: nothing under it is cheaper' : 'the leaf stays open at these multipliers'}</span></p>
		</div>`;
}
