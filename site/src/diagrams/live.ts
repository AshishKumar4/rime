// Worked drawings: a function from the knobs' values to markup. The page is built with the
// drawing at its first values; here it is drawn again as a knob moves, its elements kept so
// that styles ease from one state to the next.

/** Each knob's or pick's value, by name. */
export type State = Record<string, number>;

/** Makes `from` read as `to` does, keeping every element whose tag is unchanged. */
function patch(from: Element, to: Element): void {
	for (const { name } of [...from.attributes]) if (!to.hasAttribute(name)) from.removeAttribute(name);
	for (const { name, value } of [...to.attributes]) if (from.getAttribute(name) !== value) from.setAttribute(name, value);
	const next = [...to.childNodes];
	const now = [...from.childNodes];
	next.forEach((node, i) => {
		const old = now[i];
		if (!old) from.append(node);
		else if (node instanceof Element && old instanceof Element && node.tagName === old.tagName) patch(old, node);
		else if (node.nodeType !== Node.TEXT_NODE || old.nodeType !== Node.TEXT_NODE) old.replaceWith(node);
		else if (old.nodeValue !== node.nodeValue) old.nodeValue = node.nodeValue;
	});
	for (const old of now.slice(next.length)) old.remove();
}

/** Draws every `selector` on the page from its knobs, now and as they move. */
export function live(selector: string, view: (state: State) => string): void {
	for (const root of document.querySelectorAll<HTMLElement>(selector)) {
		const stage = root.querySelector<HTMLElement>('[data-stage]')!;
		const knobs = [...root.querySelectorAll<HTMLInputElement>('[data-knob]')];
		const picks = [...root.querySelectorAll<HTMLButtonElement>('[data-pick]')];
		const draw = () => {
			const state: State = {};
			for (const knob of knobs) {
				const [value, min, max] = [knob.valueAsNumber, Number(knob.min), Number(knob.max)];
				state[knob.dataset.knob!] = value;
				knob.style.setProperty('--at', `${(100 * (value - min)) / (max - min)}%`);
				knob.closest('label')!.querySelector('[data-value]')!.textContent = knob.value.replace('-', '−');
			}
			for (const pick of picks) if (pick.ariaPressed === 'true') state[pick.dataset.pick!] = Number(pick.value);
			const next = stage.cloneNode(false) as HTMLElement;
			next.innerHTML = view(state);
			patch(stage, next);
		};
		let taken = matchMedia('(prefers-reduced-motion: reduce)').matches;
		for (const knob of knobs) {
			knob.addEventListener('pointerdown', () => (taken = true));
			knob.addEventListener('keydown', () => (taken = true));
			knob.addEventListener('input', () => {
				taken = true;
				draw();
			});
			const beat = Number(knob.dataset.play);
			if (!beat) continue;
			let rest = 0;
			const timer = setInterval(() => {
				if (taken) return clearInterval(timer);
				if (!root.closest('.is-live') || document.hidden) return;
				// The last state stays a little before the drawing starts over.
				if (knob.value !== knob.max) knob.stepUp();
				else if (++rest < 3) return;
				else knob.value = knob.min;
				rest = 0;
				draw();
			}, beat);
		}
		for (const pick of picks) {
			pick.addEventListener('click', () => {
				for (const other of picks) if (other.dataset.pick === pick.dataset.pick) other.ariaPressed = String(other === pick);
				draw();
			});
		}
	}
}
