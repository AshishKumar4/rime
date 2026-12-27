// Where the hero draws the word, measured from the page's own layout so the
// word keeps its balance against the headline at every viewport: the copy sits
// at the bottom of the hero (src/styles/landing.css), and its height against the
// viewport's decides how much room is left above it.

/** A box in CSS pixels from the hero's top left corner. */
export interface Placement {
	/** Center of the word's ink, and its width. */
	cx: number;
	cy: number;
	width: number;
}

// The word's share of the room between the header and the headline, and, on a wide
// screen, of the hero's width: left over, the room is equal gaps above and below it.
const ROOM_SHARE = 0.72;
const WIDE_SHARE = 0.44;
// Beside a headline that reaches high up a wide screen, the word sits in the top two thirds, this far from it.
const BESIDE_SHARE = 0.66;
const BESIDE_GAP = 64;

/**
 * The word centred in the room between the header and the headline. On a tall
 * screen it spans the copy's column from its left edge; on a wide one it takes
 * the right of the hero and ends at the copy's margin, mirroring the copy on the left,
 * above the headline or beside it, whichever leaves the word larger.
 * `aspect` is the word's height over its width.
 */
export function placementFor(hero: HTMLElement, aspect: number): Placement {
	const box = hero.getBoundingClientRect();
	const w = Math.max(1, box.width);
	const h = Math.max(1, box.height);
	const lines = document.createRange();
	lines.selectNodeContents(hero.querySelector('h1')!);
	const headline = lines.getBoundingClientRect();
	const top = document.querySelector('header.header')?.getBoundingClientRect().height ?? 0;
	const margin = parseFloat(getComputedStyle(hero).paddingLeft) || 0;
	const spot = (room: number, bottom: number): Placement => {
		const width = Math.max(1, Math.min(room, (ROOM_SHARE * (bottom - top)) / aspect));
		return { width, cx: w < h ? margin + width / 2 : w - margin - width / 2, cy: (top + bottom) / 2 };
	};
	const column = w - 2 * margin;
	const widest = w < h ? column : Math.min(WIDE_SHARE * w, column);
	const above = spot(widest, headline.top - box.top);
	const beside = spot(Math.min(widest, w - margin - (headline.right - box.left) - BESIDE_GAP), BESIDE_SHARE * h);
	return w > h && beside.width > above.width ? beside : above;
}

/** The corner of the hero the copy takes: its right edge, and its top. The frost stays sparse there so the words read. */
export interface Quiet {
	right: number;
	top: number;
}

export function quietFor(hero: HTMLElement): Quiet {
	const box = hero.getBoundingClientRect();
	const copy = hero.querySelector('.hero-copy')!.getBoundingClientRect();
	const margin = parseFloat(getComputedStyle(hero).paddingLeft) || 0;
	return { right: copy.right - box.left + margin, top: copy.top - box.top - margin };
}
