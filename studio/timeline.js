// When things happen in the reel, in seconds. The picture (reel.html) and the sound (score.mjs)
// both read this, so they cannot drift apart. 120 beats a minute, cuts on the beat.
export const BEAT = 0.5;
export const CUT = { zero: 0, bag: 4, receipts: 7.5, spin: 11.5, match: 17.5, page: 21.5, give: 25.5, end: 29 };
export const WORDS = [[0, 'unsafe'], [1, 'host imports'], [2, 'allocs per token'], [3, 'negative']];
export const LINE_EVERY = 0.085;                        // one printed receipt line
export const SPIN = { up: 1.5, land: 3, run: 3.9, done: 5.1 }; // from CUT.spin
export const ROUND_EVERY = 0.066, STAMP = 3;            // from CUT.match
export const TOSS = 1.5;                               // from CUT.give: the llama flips the full stop
export const FPS = 60, W = 1920, H = 1080;
