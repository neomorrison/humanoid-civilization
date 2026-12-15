// Shapes of living things, in metres. Creatures face +x. Legs carry a 'limb' attribute so the shader can swing them.
import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const finish = (g, c, side = 0, hip = 0) => {
  g = g.index ? g.toNonIndexed() : g; const k = new T.Color(c), n = g.attributes.position.count, a = new Float32Array(n * 3), l = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { a[i * 3] = k.r; a[i * 3 + 1] = k.g; a[i * 3 + 2] = k.b; l[i * 2] = side; l[i * 2 + 1] = hip; }
  g.setAttribute('color', new T.BufferAttribute(a, 3)); g.setAttribute('limb', new T.BufferAttribute(l, 2)); g.deleteAttribute('uv'); return g;
};
export const blob = (r, x, y, z, sx, sy, sz, c, d = 1) => { const g = new T.IcosahedronGeometry(r, d); g.scale(sx, sy, sz); g.translate(x, y, z); return finish(g, c); };
export const rod = (r1, r2, l, x, y, z, c, rx = 0, rz = 0, side = 0, hip = 0) => { const g = new T.CylinderGeometry(r1, r2, l, 7); g.rotateX(rx); g.rotateZ(rz); g.translate(x, y, z); return finish(g, c, side, hip); };
const cone = (r, l, x, y, z, c) => { const g = new T.ConeGeometry(r, l, 7, 1, true); g.translate(x, y, z); return finish(g, c); };
export const join = a => mergeGeometries(a);

const leg = (x, z, l, r, c, side) => rod(r, r * .65, l, x, l / 2, z, c, 0, 0, side, l);
const four = (c, c2, l, b, hy, extra = []) => [
  blob(b, 0, l + b * .55, 0, 1.65, .95, .82, c, 2), blob(b * .5, b * 1.8, l + hy, 0, 1.3, .95, .78, c, 2), rod(b * .28, b * .44, b * 1.2, b * 1.3, l + b * .55 + hy * .28, 0, c, 0, -.75),
  leg(b * 1.05, b * .4, l + b * .3, b * .16, c2, 1), leg(b * 1.05, -b * .4, l + b * .3, b * .16, c2, -1), leg(-b * 1.05, b * .4, l + b * .3, b * .17, c2, -1), leg(-b * 1.05, -b * .4, l + b * .3, b * .17, c2, 1), ...extra];
const person = (skin, hair) => [
  rod(.075, .05, .84, 0, .42, .1, skin, 0, 0, 1, .84), rod(.075, .05, .84, 0, .42, -.1, skin, 0, 0, -1, .84), blob(.06, .05, .03, .1, 1.8, .6, .9, skin, 1), blob(.06, .05, .03, -.1, 1.8, .6, .9, skin, 1),
  blob(.2, 0, 1.18, 0, .68, 1.5, 1.02, skin, 2), blob(.17, 0, .9, 0, .8, 1.15, 1.05, skin, 2), rod(.05, .06, .12, .01, 1.46, 0, skin),
  blob(.115, .02, 1.6, 0, 1, 1.2, .9, skin, 2), blob(.125, -.025, 1.645, 0, 1, 1.02, .98, hair, 2),
  rod(.045, .035, .66, 0, 1.06, .25, skin, -.1, 0, -.7, 1.38), rod(.045, .035, .66, 0, 1.06, -.25, skin, .1, 0, .7, 1.38)];
const ear = z => blob(.045, .24, .37, z, .7, 2.6, .5, '#b39a73', 1);
export const BODIES = [
  join(four('#bda37b', '#a58a63', .11, .13, .13, [ear(.035), ear(-.035), blob(.04, -.2, .19, 0, 1, 1, 1, '#efe6d4', 1)])),
  join(four('#a8744a', '#70503a', .5, .27, .42, [rod(.01, .018, .42, .5, 1.22, .09, '#5c4634', .5, .4), rod(.01, .018, .42, .5, 1.22, -.09, '#5c4634', -.5, .4), blob(.08, -.44, .68, 0, 1, 1, 1, '#efe2cc', 1)])),
  join(four('#665243', '#4e3f35', .8, .66, .5, [rod(.11, .05, 1., 1.6, .95, 0, '#665243', 0, .18), rod(.025, .05, .7, 1.6, .95, .22, '#e9e0c9', 0, -1), rod(.025, .05, .7, 1.6, .95, -.22, '#e9e0c9', 0, -1), blob(.32, -.1, 1.75, 0, 1.3, .6, .9, '#5b4839', 2)])),
  join(four('#8d5a45', '#6d4436', .4, .2, .22, [rod(.035, .015, .5, -.5, .52, 0, '#6d4436', 0, 1.1), blob(.045, .34, .74, .07, .7, 1.3, .6, '#5a382c', 1), blob(.045, .34, .74, -.07, .7, 1.3, .6, '#5a382c', 1), blob(.06, .48, .6, 0, 1.5, .8, .8, '#7c4d3c', 1)])),
  join(person('#a8714b', '#2b211c')), join(person('#caa184', '#8a4f2c'))];

export const BROAD = join([rod(.16, .3, 4.4, 0, 2.2, 0, '#5d4a38'), rod(.08, .13, 2.4, .7, 4, .2, '#5d4a38', 0, -.7), blob(2.5, 0, 6.4, 0, 1, .82, 1, '#587a3a', 2), blob(1.8, 1.7, 5.4, .6, 1, .78, 1, '#4c6c34', 1), blob(1.8, -1.3, 5.6, -1.1, 1, .78, 1, '#64863f', 1), blob(1.5, -.4, 5.2, 1.7, 1, .75, 1, '#527337', 1)]);
export const PINE = join([rod(.12, .26, 4, 0, 2, 0, '#55412f'), ...[0, 1, 2, 3].map(i => cone(2.3 - .48 * i, 3.6, 0, 4 + 2.1 * i, 0, i % 2 ? '#3b5a3c' : '#34523a'))]);
export const CLUMP = join([blob(5, -4, 4.6, -3, 1, .75, 1, '#54743a', 0), blob(4.6, 4.5, 4.4, -4, 1, .8, 1, '#4b6b35', 0), blob(5, 1, 4.8, 4.6, 1.1, .75, 1, '#5d7d3e', 0)]);
export const PINES = join([cone(3, 12, -5, 6, -4, '#3b5a3c'), cone(3, 13, 4, 6.5, -5, '#34523a'), cone(3.2, 12, 1, 6, 5, '#38563a'), cone(2.6, 10, -5, 5, 6, '#34523a')]);
export const BUSH = join([blob(.8, 0, .55, 0, 1, .8, 1, '#6b8a45', 2), blob(.55, .6, .4, .3, 1, .8, 1, '#5f7d3d', 1), ...[0, 1, 2, 3, 4, 5].map(i => blob(.07, Math.cos(i * 1.05) * .72, .6 + .25 * Math.sin(i * 2.3), Math.sin(i * 1.05) * .72, 1, 1, 1, '#b8433a', 0))]);
const blade = (a, h, lean, c) => { const g = new T.BufferGeometry(), s = .035, x = Math.cos(a), z = Math.sin(a); g.setAttribute('position', new T.Float32BufferAttribute([x * .1 - z * s, 0, z * .1 + x * s, x * .1 + z * s, 0, z * .1 - x * s, x * (.1 + lean), h, z * (.1 + lean)], 3)); g.setAttribute('normal', new T.Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0], 3)); g.setAttribute('uv', new T.Float32BufferAttribute(6, 2)); return finish(g, c); };
export const TUFT = join([0, 1, 2, 3, 4, 5, 6, 7, 8].map(i => blade(i * 2.4, .3 + .07 * (i % 4), .06 + .03 * (i % 3), i % 2 ? '#ffffff' : '#dddddd')));
export const ROCK = join([blob(.7, 0, .25, 0, 1.2, .7, 1, '#8f897f', 1), blob(.4, .8, .12, .4, 1, .7, 1.2, '#7f7a72', 0)]);
export const BONES = join([blob(.11, 0, .08, 0, 1.1, .9, .9, '#e6dfcc', 1), rod(.02, .02, .45, .3, .03, .1, '#ded6c0', 0, 1.57), rod(.02, .02, .4, .25, .03, -.12, '#ded6c0', .2, 1.5), ...[0, 1, 2].map(i => rod(.012, .012, .3, .2 + .08 * i, .05, 0, '#ded6c0', 1.5))]);
