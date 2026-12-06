// Smart Crosswalk Monitor: the yield rules and the geometry they use.
// No DOM or video here, so the rules can be tested with made-up tracks
// (see tests/rules.test.mjs). app.js imports everything below.

export const WAIT_TO_YIELD = 0.8;    // seconds stopped near the crossing that count as yielding
export const DECIDE_WINDOW = 0.6;    // seconds after entering the crossing to decide the outcome

// ---------- boxes ----------
export function nms(list) {
  list.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of list) if (!keep.some((k) => iou(k, b) > 0.45 || containment(b, k) > 0.8)) keep.push(b);
  return keep;
}

export function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
}
export function containment(a, b) { // share of a inside b
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  return (Math.max(0, x2 - x1) * Math.max(0, y2 - y1)) / (a.w * a.h || 1);
}

export const cx = (b) => b.x + b.w / 2;
export const cy = (b) => b.y + b.h / 2;
export const lerp = (a, b, k) => a + (b - a) * k;

// ---------- crosswalk geometry ----------
export function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
export function fractionInPoly(b, poly) {
  let n = 0;
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
    if (pointInPoly(b.x + ((i + 0.5) / 6) * b.w, b.y + ((j + 0.5) / 6) * b.h, poly)) n++;
  }
  return n / 36;
}
export function grow(b, k) { return { x: b.x - b.w * k / 2, y: b.y - b.h * k / 2, w: b.w * (1 + k), h: b.h * (1 + k) }; }

// ---------- rules ----------
// Pedestrians: marks who is on the crossing and counts each person once.
// Returns the pedestrians on the crossing now.
export function markPeds(tracks, poly, t, counts) {
  const pedsOn = [];
  for (const p of tracks) {
    if (p.kind !== "ped" || !p.id) continue;
    const fresh = t - p.last < 0.5;
    const inZ = fresh && pointInPoly(cx(p.box), p.box.y + p.box.h * 0.92, poly);
    if (inZ && !p.inZone) p.zoneEnterT = t;
    if (!inZ) p.zoneEnterT = null;
    p.inZone = inZ;
    if (inZ && !p.everInZone) { p.everInZone = true; counts.cross++; }
    if (inZ) pedsOn.push(p);
  }
  return pedsOn;
}

// Vehicles: works out movement and position, then calls onViolation(v, nPeds)
// for a moving vehicle that entered while someone had priority, or onFinish(v)
// once the decision window has passed or the vehicle left the crossing.
export function stepVehicles(tracks, pedsOn, poly, diag, t, dt, motionOf, onViolation, onFinish) {
  for (const v of tracks) {
    if (v.kind !== "veh" || !v.id) continue;
    const fresh = t - v.last < 0.5;
    // movement: displacement over ~0.5 s, backed up by background subtraction
    const past = v.hist.find((h) => t - h.t <= 0.6) || v.hist[0];
    const span = Math.max(0.15, t - past.t);
    const speed = Math.hypot(cx(v.box) - past.x, cy(v.box) - past.y) / diag / span; // diagonals per second
    v.motion = motionOf(v.box);
    v.moving = speed > 0.025 || (v.motion > 0.3 && speed > 0.01);

    const frac = fractionInPoly(v.box, poly);
    const inZ = fresh && frac >= 0.3;
    const near = !inZ && fractionInPoly(grow(v.box, 0.35), poly) > 0;

    if (!inZ && near && !v.moving && pedsOn.length && v.outcome == null) v.waitT += dt;

    if (inZ && v.enterT == null) v.enterT = t;
    // ignore a one-frame brush with the edge of the crossing
    if (!inZ && v.enterT != null && v.outcome == null && t - v.enterT < 0.25) v.enterT = null;
    if (v.enterT != null && v.outcome == null) {
      const hadPriority = pedsOn.filter((p) => p.zoneEnterT != null && p.zoneEnterT <= v.enterT + 0.3);
      if (v.moving && hadPriority.length && v.waitT < WAIT_TO_YIELD) {
        onViolation(v, hadPriority.length);
      } else if (t - v.enterT > DECIDE_WINDOW || !inZ) {
        onFinish(v);
      }
    }
    v.inZone = inZ;
  }
}

// The outcome for a vehicle that is done: "yield" if it waited long enough,
// "clear" otherwise, or null if it never entered the crossing or is already decided.
export function finalOutcome(v) {
  if (v.outcome != null || v.enterT == null || !v.id) return null;
  return v.waitT >= WAIT_TO_YIELD ? "yield" : "clear";
}
