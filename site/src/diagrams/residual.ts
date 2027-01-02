// The bounded residual's picture: a floor no kernel beats, a roofline over it, and a learned
// residual that wanders once shapes leave the training set. Seconds are in log units, and a
// shape is a place from 0 to 1 along its axis.

/** The shapes the residual was fitted on. */
export const SEEN = [0.1, 0.56];
/** The residual's cap, B. */
export const CAP = 0.6;
/** The log seconds the plot spans, bottom to top. */
export const SPAN = [-1.05, 3.25];

export const floor = (shape: number): number => 0.2 + 2.2 * shape;
export const roofline = (shape: number): number => floor(shape) + 0.34;
/** What the model says with nothing holding it. */
export const raw = (shape: number): number => 0.16 * Math.sin(13 * shape + 0.6) - 13 * Math.max(0, shape - SEEN[1]) ** 2;
export const capped = (residual: number): number => CAP * Math.tanh(residual / CAP);
export const blackBox = (shape: number): number => roofline(shape) + raw(shape);
export const estimate = (shape: number): number => Math.max(floor(shape), roofline(shape) + capped(raw(shape)));
/** The spread of the estimate, wider where the model has seen nothing. */
export const spread = (shape: number): number => 0.09 + 0.42 * Math.max(0, shape - SEEN[1], SEEN[0] - shape);
/** The estimate's interval `deviations` wide, never under the floor. */
export const interval = (shape: number, deviations: number): [number, number] => {
	const middle = roofline(shape) + capped(raw(shape));
	return [Math.max(floor(shape), middle - deviations * spread(shape)), Math.max(floor(shape), middle + deviations * spread(shape))];
};
export const DEVIATIONS = { 80: 1.2816, 95: 1.96 };

/** Where a log time sits in the plot, in percent from its top. */
export const height = (seconds: number): number => (100 * (SPAN[1] - seconds)) / (SPAN[1] - SPAN[0]);
/** The same for the small plot of the cap, which spans a raw residual of 2.6 either way and a cap's worth of height. */
export const REACH = 2.6;
export const bend = (residual: number): [number, number] => [50 + (50 * residual) / REACH, 50 - (34 * capped(residual)) / CAP];
