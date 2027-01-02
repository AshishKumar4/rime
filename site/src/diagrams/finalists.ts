// Candidate schedules as lognormal runtimes: the chance each is the fastest, which ones that
// keeps, and the precision-weighted update a simulated timing makes (rime-facts' bounds::
// select_candidates and online_cal::fuse_oracle_estimate).

export interface Runtime {
	/** Log microseconds, and their spread. */
	mu: number;
	sigma: number;
}

export const PRIORS: Runtime[] = [
	{ mu: 2.962, sigma: 0.075 },
	{ mu: 2.93, sigma: 0.085 },
	{ mu: 3.2, sigma: 0.07 },
	{ mu: 3.43, sigma: 0.095 },
	{ mu: 3.3, sigma: 0.06 },
];
/** What tsim times each finalist at. */
export const TIMED: Record<number, Runtime> = { 0: { mu: 2.9, sigma: 0.035 }, 1: { mu: 3.0, sigma: 0.035 } };
/** A candidate less likely than this to be the fastest is dropped. */
export const MIN_PROB_BEST = 0.05;

export const density = ({ mu, sigma }: Runtime, at: number): number => Math.exp(-0.5 * ((at - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));

/** Each candidate's chance of being the fastest: its density times every other's chance of being slower. */
export function probBest(runs: Runtime[]): number[] {
	const step = 0.001;
	const grid = Array.from({ length: 1601 }, (_, i) => 2.3 + i * step);
	const below = runs.map((run) => {
		let sum = 0;
		return grid.map((at) => (sum += density(run, at) * step));
	});
	return runs.map((run, i) => grid.reduce((sum, at, k) => sum + density(run, at) * step * runs.reduce((slower, _, j) => (j === i ? slower : slower * (1 - below[j][k])), 1), 0));
}

/** A prior and a timing, weighted by precision. */
export function fuse(prior: Runtime, timing: Runtime): Runtime {
	const [a, b] = [prior.sigma ** -2, timing.sigma ** -2];
	return { mu: (a * prior.mu + b * timing.mu) / (a + b), sigma: (a + b) ** -0.5 };
}

export const KEPT = probBest(PRIORS).map((chance) => chance >= MIN_PROB_BEST);
export const FUSED = PRIORS.map((prior, i) => (KEPT[i] ? fuse(prior, TIMED[i]) : prior));
