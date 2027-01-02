// A search's candidates through the checks a CPU can run, cheapest check first, and the few
// that reach a GPU.
import type { State } from './live';

/** The check that stops each candidate; 6 reaches silicon. */
const FATES = [0, 3, 1, 3, 6, 0, 2, 3, 0, 1, 3, 4, 3, 0, 3, 2, 3, 5, 0, 3, 6, 1, 3, 4];
export const STAGES = [
	{ short: 'seen before?', name: 'TargetArtifactKey', does: 'seen before, so its artifact and verdicts are reused', stops: 'already built' },
	{ short: 'certified', name: 'certify_kernel', does: 'SSA optimizer, static checks, protocol and overlap audit', stops: 'refused' },
	{ short: 'assembled', name: 'ptxas, nvdisasm', does: 'registers, spills and SASS read from the ELF', stops: 'spills' },
	{ short: 'finalists', name: 'select_candidates', does: 'floors, residuals and spreads keep the overlapping few', stops: 'dominated' },
	{ short: 'race-free', name: 'nvgpu-lean', does: '--races and --unwritten on an emulated GPU', stops: 'races' },
	{ short: 'faster', name: 'tsim', does: 'cycles and stalls, against the parent', stops: 'slower' },
	{ short: 'on silicon', name: 'silicon', does: 'timed on the GPU, and the timing calibrates the next round', stops: '' },
];
export const START: State = { stage: 4 };

export function view({ stage }: State): string {
	const left = (at: number) => FATES.filter((fate) => fate >= at).length;
	const tiles = FATES.map((fate) => {
		const gone = fate < stage;
		return `<i class="${gone ? 'gone' : fate === stage && stage < 6 ? 'stops' : ''}"></i>`;
	}).join('');
	const { name, does, stops } = STAGES[stage];
	const stopped = FATES.filter((fate) => fate === stage).length;
	return `<ol class="stations">${STAGES.map((station, i) => `<li class="${i === stage ? 'now' : i < stage ? 'past' : ''} ${i === 6 ? 'gpu' : ''}"><b>${station.short}</b><span class="num">${i <= stage ? left(i) : ''}</span></li>`).join('')}</ol>
		<div class="batch"><div class="tiles">${tiles}</div>
			<p class="box ${stage === 6 ? 'amber' : 'ice'}"><b class="mono">${name}</b><span>${does}</span><small class="num">${stage === 6 ? `${left(6)} of ${FATES.length} candidates ever needed the GPU` : `${stopped} of ${left(stage)} stop here: ${stops}`}</small></p></div>`;
}
