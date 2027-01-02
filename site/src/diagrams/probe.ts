// What a startup probe does to a price: every share of a kernel's time scales by the part of
// the chip it waits on, and every launch adds the gap that was measured
// (rime-facts' NodeSiliconProfile::runtime_multiplier_from_clock and adjust_work_seconds).

export const PARTS = ['clock', 'dram', 'l2', 'tensor'] as const;
export type Part = (typeof PARTS)[number];
/** How fast this node runs each part beside its datasheet, and its launch gap in microseconds. */
export type Node = Record<Part, number> & { gap: number };

export const CATALOG: Node = { clock: 1, dram: 1, l2: 1, tensor: 1, gap: 0.8 };
export const THROTTLED: Node = { clock: 0.86, dram: 0.74, l2: 0.9, tensor: 0.88, gap: 1.9 };

/** Two schedules for one region: microseconds of catalog time each part takes, and launches. */
export const SCHEDULES = {
	split: { name: '4 kernels', launches: 4, work: { clock: 1.2, dram: 6.2, l2: 0.9, tensor: 3.2 } },
	fused: { name: '1 fused kernel', launches: 1, work: { clock: 4.9, dram: 4.1, l2: 0.9, tensor: 4.1 } },
};
export type Schedule = (typeof SCHEDULES)[keyof typeof SCHEDULES];

export const catalogWork = ({ work }: Schedule): number => PARTS.reduce((sum, part) => sum + work[part], 0);
/** Microseconds of device work on the node. */
export const work = (schedule: Schedule, node: Node): number => PARTS.reduce((sum, part) => sum + schedule.work[part] / node[part], 0);
export const gaps = ({ launches }: Schedule, node: Node): number => launches * node.gap;
export const seconds = (schedule: Schedule, node: Node): number => work(schedule, node) + gaps(schedule, node);
/** The work's slope, m: how much longer the node takes than the datasheet says. */
export const slope = (schedule: Schedule, node: Node): number => work(schedule, node) / catalogWork(schedule);

/** The plot: catalog microseconds across, this node's up. */
export const PLOT = { across: 18, up: 40 };
/** Microseconds a full bar holds, until a node needs more. */
export const SCALE = 30;
/** A schedule's line on a node, from no work to the plot's far side. */
export const line = (schedule: Schedule, node: Node): string =>
	`M0 ${100 - (100 * gaps(schedule, node)) / PLOT.up}L100 ${100 - (100 * (gaps(schedule, node) + slope(schedule, node) * PLOT.across)) / PLOT.up}`;
