// Foley, synthesised, and off until asked for.
import { $ } from './lib.js';

let ac = null, bus = null, on = false, lastDrip = 0;
const tone = (type, from, to, t, dur, vol) => {
  const o = ac.createOscillator(), g = ac.createGain(); o.type = type;
  o.frequency.setValueAtTime(from, t); o.frequency.exponentialRampToValueAtTime(to, t + dur);
  g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(vol, t + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g).connect(bus); o.start(t); o.stop(t + dur + 0.02);
};
export const sound = {
  drip() { if (!on || ac.currentTime - lastDrip < 0.045) return; lastDrip = ac.currentTime; const f = 760 + Math.random() * 420; tone('sine', f, f * 1.9, lastDrip, 0.07, 0.09); },
  beep() { if (on) tone('sine', 880, 878, ac.currentTime, 0.09, 0.07); },
  well(ok) { if (!on) return; ok ? tone('sine', 520, 700, ac.currentTime, 0.06, 0.08) : tone('triangle', 190, 90, ac.currentTime, 0.16, 0.16); },
  whirr(up) { if (on) tone('sawtooth', up ? 60 : 420, up ? 420 : 60, ac.currentTime, 0.9, 0.035); },
  thunk() { if (on) tone('sine', 150, 48, ac.currentTime, 0.14, 0.3); },
};
export function soundSwitch() {
  const b = $('sound');
  b.addEventListener('click', () => {
    on = !on; b.setAttribute('aria-pressed', on); b.textContent = on ? 'sound on' : 'sound off';
    if (on && !ac) { ac = new AudioContext(); bus = ac.createGain(); bus.gain.value = 0.8; bus.connect(ac.destination); }
    if (on) { ac.resume(); sound.thunk(); }
  });
}
