// The colors of the frost in each theme, for the hero and the cards below it.

import type { Finish } from './gl';
import type { Theme } from './hero';

export type Color = [number, number, number];

/** What lies behind the glass. */
export interface Sky {
	/** A base color, and what it gains toward the top. */
	base: Color;
	rise: Color;
	/** Three curtains of aurora, and a glow low on the right. */
	curtains: [Color, Color, Color];
	glow: Color;
}

export interface Palette {
	sky: Sky;
	/** Ice: the two tints its facets take, the color of a facet turned from the light, and how strongly it takes it. */
	ice: [Color, Color];
	shade: Color;
	rim: number;
	/** How much ice brightens what it shows, and how hard its facets flash. */
	lens: number;
	glint: number;
	/** The light of water freezing, and the fog before it does. */
	front: Color;
	fog: Color;
	finish: Finish;
}

export const PALETTES: Record<Theme, Palette> = {
	dark: {
		sky: {
			base: [0.008, 0.02, 0.042],
			rise: [0.008, 0.02, 0.05],
			curtains: [
				[0.03, 0.42, 0.46],
				[0.16, 0.13, 0.5],
				[0.02, 0.2, 0.34],
			],
			glow: [0.1, 0.06, 0.13],
		},
		ice: [
			[0.42, 0.68, 0.86],
			[0.52, 0.56, 0.92],
		],
		shade: [0.01, 0.05, 0.12],
		rim: 0.55,
		lens: 1.15,
		glint: 2.6,
		front: [0.35, 0.95, 1.25],
		fog: [0.07, 0.115, 0.165],
		finish: { threshold: 0.62, glow: [0.5, 0.55], vignette: 0.55, knee: 0.8 },
	},
	light: {
		sky: {
			base: [0.88, 0.945, 0.985],
			rise: [-0.12, -0.07, -0.01],
			curtains: [
				[-0.34, -0.08, -0.01],
				[-0.16, -0.17, 0],
				[-0.16, -0.05, 0],
			],
			glow: [0.1, 0.03, -0.02],
		},
		ice: [
			[0.46, 0.44, 0.4],
			[0.42, 0.4, 0.42],
		],
		shade: [0.1, 0.35, 0.6],
		rim: 0.85,
		lens: 0.82,
		glint: 0.7,
		front: [0.3, 0.3, 0.25],
		fog: [0.93, 0.96, 0.985],
		finish: { threshold: 1, glow: [0.1, 0.08], vignette: 0.1, knee: 1 },
	},
};
