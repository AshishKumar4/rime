// Live ranges before and after the allocator: closed intervals, sorted by start, each given
// the first register whose last value is dead (rime-ptx's coalesce::allocate).

/** The first and last instruction that holds each value. */
export const RANGES = [[0, 97], [2, 27], [4, 11], [7, 93], [9, 35], [13, 21], [23, 41], [29, 47], [37, 59], [43, 53], [49, 71], [55, 65], [61, 79], [67, 75], [73, 100], [77, 89], [81, 97]];
/** The last instruction. */
export const LENGTH = 100;

export const PHYSICAL: number[] = [];
const dead: number[] = [];
for (const [start, end] of RANGES) {
	const free = dead.findIndex((last) => last < start);
	const register = free < 0 ? dead.length : free;
	dead[register] = end;
	PHYSICAL.push(register);
}
export const REGISTERS = dead.length;
