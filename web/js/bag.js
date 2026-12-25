// The bag: blood as a two-ink halftone print that sloshes. A 1D spring line is the surface, and
// every token the page model writes drops a ripple into it.
import { $, calm, clamp, loop, program } from './lib.js';

const VS = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`;

const FS = `#version 300 es
precision highp float;
uniform vec2 R; uniform float D,T; uniform float H[64]; uniform vec4 P[8]; uniform vec3 M;
out vec4 o;
float h(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
float surf(float x){float t=clamp(x/R.x,0.,1.)*63.;int i=int(t);return mix(H[i],H[min(i+1,63)],smoothstep(0.,1.,fract(t)));}
// darkness of the blood at a point, 0 bright .. 1 venous
float shade(vec2 c){
  float d=(c.y-surf(c.x))/R.y;
  vec2 q=c*.0042; float t=T*.13;
  vec2 w=vec2(n(q+vec2(t,-t*.6)),n(q*1.1+vec2(7.3-t*.7,t)));
  float m=n(q*1.5+w*2.6+vec2(-t,t*.5));
  float e=min(c.x,R.x-c.x)/R.x;
  float s=.10+.42*smoothstep(0.,1.05,d)+.62*(m-.42)+.34*smoothstep(.12,0.,e);
  for(int i=0;i<8;i++){ if(P[i].w<=0.)continue;
    float a=T-P[i].z,r=length(c-P[i].xy),k=(r-a*250.)/34.;
    s+=P[i].w*exp(-a*1.7)*(exp(-k*k)-.8*exp(-pow(k+1.4,2.)))*.75;}
  s-=M.z*.5*exp(-dot(c-M.xy,c-M.xy)/16000.);
  return clamp(s,0.,1.);
}
float dots(vec2 p,float ang,float pitch,out vec2 cen){
  float a=cos(ang),b=sin(ang);mat2 r=mat2(a,-b,b,a);vec2 q=r*p/pitch,g=floor(q)+.5;
  cen=transpose(r)*(g*pitch);return length(q-g)*pitch;}
void main(){
  vec2 p=vec2(gl_FragCoord.x,R.y*D-gl_FragCoord.y)/D;
  float y=surf(p.x),aa=.7/D,PT=7.;
  vec2 c; float r=dots(p,.40,PT,c);
  vec3 red=vec3(.847,.063,.184),dark=vec3(.545,.024,.125),pink=vec3(1.,.44,.52),vinyl=vec3(.957,.875,.882);
  float s=shade(c);
  vec3 blood=mix(red,dark,1.-smoothstep(-aa,aa,r-sqrt(s)*PT*.74));
  // highlight plate, second screen angle
  vec2 c2; float r2=dots(p,1.22,PT*.86,c2);
  float g=.85*exp(-pow((c2.x/R.x-.045)/.012,2.))*smoothstep(1.,.2,c2.y/R.y)
         +.55*exp(-pow((c2.x/R.x-.962)/.007,2.))*smoothstep(1.,.35,c2.y/R.y)
         +.7*smoothstep(.40,.0,s)*smoothstep(.02,.2,(c2.y-y)/R.y);
  float dp=p.y-y; g=max(g,.9*exp(-pow((c2.y-surf(c2.x)-15.)/7.,2.)));
  blood=mix(blood,pink,1.-smoothstep(-aa,aa,r2-sqrt(clamp(g*.5,0.,1.))*PT*.62));
  // film left on the vinyl above the surface
  vec2 c3; float r3=dots(p,.40,5.,c3);
  float film=.30*exp(-(y-c3.y)/26.)+.10*n(c3*.02);
  vec3 air=mix(vinyl,vec3(.93,.52,.58),1.-smoothstep(-aa,aa,r3-sqrt(clamp(film,0.,1.))*3.6));
  vec3 col=mix(air,blood,smoothstep(-aa,aa,dp));
  col=mix(col,vec3(.32,.01,.07),1.-smoothstep(1.1-aa,1.1+aa,abs(dp)));
  o=vec4(col,1);
}`;

export function bag() {
  const canvas = $('fluid'), hero = $('top');
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
  const quiet = { drop() {} };
  if (!gl) return quiet;
  let u;
  try { const prog = program(gl, VS, FS); gl.useProgram(prog.p); u = prog.u; } catch (e) { console.warn(e); canvas.remove(); return quiet; }
  gl.bindVertexArray(gl.createVertexArray());

  const N = 64, y = new Float32Array(N), v = new Float32Array(N), H = new Float32Array(N), pulses = new Float32Array(32);
  let next = 0, w = 1, hgt = 1, time = 0, scroll = scrollY, mx = -999, my = -999, glow = 0, over = false, lx = 0;
  const kick = (x, amp, wide = 3) => { const c = (x / w) * N; for (let i = 0; i < N; i++) v[i] += amp * Math.exp(-(((i - c) / wide) ** 2)); };

  hero.addEventListener('pointermove', (e) => {
    const r = hero.getBoundingClientRect(), x = e.clientX - r.left;
    if (over) kick(x, clamp((x - lx) * 1.5, -70, 70) * Math.exp(-Math.abs(e.clientY - r.top - level()) / 170), 4);
    [mx, my, lx, over] = [x, e.clientY - r.top, x, true];
  });
  hero.addEventListener('pointerleave', () => { over = false; });
  const level = () => Math.max(64, hgt * 0.088) + scroll * 1.22;

  const frame = (dt) => {
    const d = Math.min(2, devicePixelRatio || 1), cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (cw !== w || ch !== hgt || canvas.width !== Math.round(cw * d)) { [w, hgt] = [cw, ch]; canvas.width = Math.round(cw * d); canvas.height = Math.round(ch * d); gl.viewport(0, 0, canvas.width, canvas.height); }
    const s = scrollY, dv = clamp(s - scroll, -80, 80); scroll = s;
    if (dv) for (let i = 0; i < N; i++) v[i] += dv * Math.sin((i / N) * 5 + 0.6) * 1.8;
    for (let pass = 0; pass < 2; pass++) {
      const h = dt / 2;
      for (let i = 0; i < N; i++) { const l = y[Math.max(0, i - 1)], r = y[Math.min(N - 1, i + 1)]; v[i] += ((l + r - 2 * y[i]) * 620 - y[i] * 16 - v[i] * 1.5) * h; }
      for (let i = 0; i < N; i++) y[i] = clamp(y[i] + v[i] * h, -44, 44);
    }
    time += dt; glow += ((over ? 1 : 0) - glow) * Math.min(1, dt * 6);
    const L = level();
    for (let i = 0; i < N; i++) H[i] = L + y[i] + Math.sin(i * 0.17 + time * 1.1) * 3.4 + Math.sin(i * 0.31 - time * 0.8) * 1.8;
    gl.uniform2f(u.R, w, hgt); gl.uniform1f(u.D, d); gl.uniform1f(u.T, time);
    gl.uniform1fv(u.H, H); gl.uniform4fv(u.P, pulses); gl.uniform3f(u.M, mx, my, glow);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  if (calm.matches) { frame(0.016); addEventListener('resize', () => frame(0)); return quiet; }
  loop(hero, frame);
  setTimeout(() => kick(w * 0.3, 260, 9), 250);

  return {
    /** A token landed: ring the fluid at a fraction of the width. */
    drop(at = Math.random()) {
      const x = w * (0.06 + 0.88 * at), side = at < 0.5 ? w * (0.02 + 0.06 * Math.random()) : w * (0.92 + 0.06 * Math.random());
      kick(x, 46, 1.6);
      pulses.set([side, hgt * (0.3 + 0.6 * Math.random()), time, 0.9], next * 4);
      next = (next + 1) % 8;
    },
  };
}
