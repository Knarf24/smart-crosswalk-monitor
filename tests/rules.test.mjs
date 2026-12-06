// Tests for the yield rules in rules.mjs, using made-up tracks on a
// 1000 x 600 frame with a crossing from y = 300 to y = 400.
// Run with: node --test tests/*.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import {
  WAIT_TO_YIELD, iou, containment, nms, pointInPoly, fractionInPoly, grow,
  markPeds, stepVehicles, finalOutcome,
} from "../rules.mjs";

const W = 1000, H = 600, DIAG = Math.hypot(W, H);
const POLY = [[0, 300], [1000, 300], [1000, 400], [0, 400]];

function ped(id, x, y, t) {
  // a 40 x 100 person whose feet are at (x, y)
  return { kind: "ped", id, box: { x: x - 20, y: y - 100 / 0.92, w: 40, h: 100 }, last: t,
    inZone: false, everInZone: false, zoneEnterT: null };
}
function veh(id, x, y, t, hist) {
  // an 80 x 60 vehicle centred on (x, y); hist gives earlier centres
  return { kind: "veh", id, box: { x: x - 40, y: y - 30, w: 80, h: 60 }, last: t,
    hist: hist || [{ t, x, y }], inZone: false, enterT: null, waitT: 0, outcome: null, moving: false, motion: 0 };
}
function moveTo(v, x, y, t) {
  v.box = { x: x - 40, y: y - 30, w: 80, h: 60 }; v.last = t; v.hist.push({ t, x, y });
}
function run(tracks, t, dt, counts = { cross: 0 }, motion = 0) {
  const pedsOn = markPeds(tracks, POLY, t, counts);
  const out = [];
  stepVehicles(tracks, pedsOn, POLY, DIAG, t, dt, () => motion,
    (v, n) => { v.outcome = "violation"; out.push(["violation", v.id, n]); },
    (v) => { const o = finalOutcome(v); if (o) { v.outcome = o; out.push([o, v.id]); } });
  return { pedsOn, out, counts };
}

test("pointInPoly and fractionInPoly", () => {
  assert.equal(pointInPoly(500, 350, POLY), true);
  assert.equal(pointInPoly(500, 450, POLY), false);
  assert.equal(fractionInPoly({ x: 100, y: 310, w: 50, h: 50 }, POLY), 1);
  assert.equal(fractionInPoly({ x: 100, y: 500, w: 50, h: 50 }, POLY), 0);
  const half = fractionInPoly({ x: 100, y: 250, w: 60, h: 100 }, POLY);
  assert.ok(half > 0.4 && half < 0.6, `about half inside, got ${half}`);
});

test("grow keeps the centre and scales the box", () => {
  const g = grow({ x: 100, y: 100, w: 100, h: 50 }, 0.5);
  assert.deepEqual(g, { x: 75, y: 87.5, w: 150, h: 75 });
});

test("iou, containment and nms", () => {
  const a = { x: 0, y: 0, w: 10, h: 10 }, b = { x: 5, y: 0, w: 10, h: 10 };
  assert.ok(Math.abs(iou(a, b) - 50 / 150) < 1e-9);
  assert.equal(containment({ x: 2, y: 2, w: 4, h: 4 }, a), 1);
  const kept = nms([
    { ...a, score: 0.6 }, { x: 1, y: 0, w: 10, h: 10, score: 0.9 }, { x: 50, y: 50, w: 10, h: 10, score: 0.5 },
  ]);
  assert.deepEqual(kept.map((k) => k.score), [0.9, 0.5]);
});

test("a pedestrian on the crossing is counted once", () => {
  const p = ped(1, 500, 350, 1);
  const counts = { cross: 0 };
  assert.equal(run([p], 1, 0.1, counts).pedsOn.length, 1);
  assert.equal(p.zoneEnterT, 1);
  run([p], 1.1, 0.1, counts); p.last = 1.1;
  assert.equal(counts.cross, 1);
  assert.equal(p.zoneEnterT, 1, "entry time kept while still on the crossing");
});

test("unconfirmed or stale pedestrians are ignored", () => {
  const unconfirmed = ped(0, 500, 350, 1);
  const stale = ped(2, 500, 350, 0);
  const r = run([unconfirmed, stale], 1, 0.1);
  assert.equal(r.pedsOn.length, 0);
  assert.equal(r.counts.cross, 0);
});

test("a moving vehicle that enters while someone is on the crossing did not yield", () => {
  const p = ped(1, 200, 350, 1);
  const v = veh(1, 600, 500, 1);
  run([p, v], 1, 0.1);
  moveTo(v, 600, 350, 1.3); p.last = 1.3;
  const r = run([p, v], 1.3, 0.3);
  assert.deepEqual(r.out, [["violation", 1, 1]]);
});

test("a vehicle that waits near the crossing and then goes yielded", () => {
  const p = ped(1, 200, 350, 1);
  const v = veh(1, 600, 425, 1); // just below the crossing, touching it once grown
  let t = 1;
  for (; t < 2.01; t = +(t + 0.1).toFixed(1)) { p.last = t; v.last = t; v.hist.push({ t, x: 600, y: 425 }); run([p, v], t, 0.1); }
  assert.ok(v.waitT >= WAIT_TO_YIELD, `waited ${v.waitT}`);
  // the pedestrian leaves, then the car drives through
  const outs = [];
  for (const [y, dt] of [[400, 0.2], [350, 0.2], [300, 0.2], [250, 0.2]]) {
    t = +(t + dt).toFixed(1); moveTo(v, 600, y, t);
    outs.push(...run([v], t, dt).out);
  }
  assert.deepEqual(outs, [["yield", 1]]);
});

test("a vehicle on an empty crossing passed clear", () => {
  const v = veh(1, 600, 500, 1);
  run([v], 1, 0.1);
  moveTo(v, 600, 350, 1.3);
  assert.deepEqual(run([v], 1.3, 0.3).out, []);
  moveTo(v, 600, 340, 2.0);
  assert.deepEqual(run([v], 2.0, 0.7).out, [["clear", 1]]);
});

test("a pedestrian who steps on after the vehicle entered does not count against it", () => {
  const v = veh(1, 600, 500, 1);
  run([v], 1, 0.1);
  moveTo(v, 600, 350, 1.3);
  run([v], 1.3, 0.3);
  const p = ped(1, 200, 350, 2.0);
  moveTo(v, 600, 330, 2.0);
  const r = run([p, v], 2.0, 0.7);
  assert.deepEqual(r.out, [["clear", 1]]);
});

test("a stopped vehicle inside the crossing is not a violation", () => {
  const p = ped(1, 200, 350, 1);
  const v = veh(1, 600, 350, 1, [{ t: 0.5, x: 600, y: 350 }, { t: 1, x: 600, y: 350 }]);
  const r = run([p, v], 1, 0.1);
  assert.equal(v.moving, false);
  assert.deepEqual(r.out, []);
});

test("background motion alone does not make a still vehicle move", () => {
  const v = veh(1, 600, 500, 1, [{ t: 0.5, x: 600, y: 500 }, { t: 1, x: 600, y: 500 }]);
  run([v], 1, 0.1, { cross: 0 }, 0.9);
  assert.equal(v.motion, 0.9);
  assert.equal(v.moving, false);
});

test("a one-frame brush with the edge is forgotten", () => {
  const v = veh(1, 600, 500, 1);
  moveTo(v, 600, 350, 1.1);
  run([v], 1.1, 0.1);
  assert.equal(v.enterT, 1.1);
  moveTo(v, 600, 500, 1.2);
  const r = run([v], 1.2, 0.1);
  assert.equal(v.enterT, null);
  assert.deepEqual(r.out, []);
});

test("finalOutcome", () => {
  assert.equal(finalOutcome({ id: 1, enterT: null, outcome: null, waitT: 2 }), null);
  assert.equal(finalOutcome({ id: 0, enterT: 1, outcome: null, waitT: 2 }), null);
  assert.equal(finalOutcome({ id: 1, enterT: 1, outcome: "violation", waitT: 0 }), null);
  assert.equal(finalOutcome({ id: 1, enterT: 1, outcome: null, waitT: WAIT_TO_YIELD }), "yield");
  assert.equal(finalOutcome({ id: 1, enterT: 1, outcome: null, waitT: 0.1 }), "clear");
});
