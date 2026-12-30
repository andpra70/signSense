import {
  CLASS_NAMES,
  OVERLAPPING_TWO_HAND_GESTURES,
  SEPARATED_TWO_HAND_GESTURES,
  TWO_HAND_GESTURES,
} from './gestures';

export interface Landmark3D {
  x: number;
  y: number;
  z: number;
}

export interface HandednessCategory {
  score: number;
  categoryName: string;
}

export interface FilteredHands {
  hands: Landmark3D[][];
  handedness: HandednessCategory[][];
}

export interface CropBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

const WRIST = 0;
const FINGERTIPS = [4, 8, 12, 16, 20];
const MCP_JOINTS = [5, 9, 13, 17];
const WRIST_DIST_IDX = [...FINGERTIPS, ...MCP_JOINTS];
const ANGLE_TRIPLES: Array<[number, number, number]> = [
  [1, 2, 3], [2, 3, 4],       // Pollice
  [0, 5, 6], [5, 6, 8],       // Indice
  [0, 9, 10], [9, 10, 12],    // Medio
  [0, 13, 14], [13, 14, 16],  // Anulare
  [0, 17, 18], [17, 18, 20],  // Mignolo
];
const ADJ_TIPS: Array<[number, number]> = [
  [4, 8], [8, 12], [12, 16], [16, 20], [4, 12], [4, 16], [4, 20],
];

export const HAND_FEAT_DIM = 63 + 3 + 9 + 7 + 10 + 3; // 95
export const TOTAL_LANDMARK_FEAT_DIM = HAND_FEAT_DIM * 2 + 7; // 197

// MediaPipe 21-point hand skeleton bone edges
export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const TWO_HAND_MASK = new Float32Array(
  CLASS_NAMES.map((name) => (TWO_HAND_GESTURES.has(name) ? 1 : 0)),
);

const ONE_HAND_MASK = new Float32Array(
  CLASS_NAMES.map((name) => (SEPARATED_TWO_HAND_GESTURES.has(name) ? 0 : 1)),
);

const OVERLAP_INDICES = new Set<number>(
  CLASS_NAMES.map((name, i) => (OVERLAPPING_TWO_HAND_GESTURES.has(name) ? i : -1)).filter((i) => i >= 0),
);

function norm3(dx: number, dy: number, dz: number): number {
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function cosineAngle(a: number[], b: number[], c: number[]): number {
  const v1x = a[0] - b[0];
  const v1y = a[1] - b[1];
  const v1z = a[2] - b[2];
  const v2x = c[0] - b[0];
  const v2y = c[1] - b[1];
  const v2z = c[2] - b[2];
  const denom = norm3(v1x, v1y, v1z) * norm3(v2x, v2y, v2z);
  if (denom < 1e-6) return 0;
  const dot = v1x * v2x + v1y * v2y + v1z * v2z;
  return Math.max(-1, Math.min(1, dot / denom));
}

function singleHandFeatures(pts: number[][], handedCode: number): { feat: Float32Array; scale: number } {
  const feat = new Float32Array(HAND_FEAT_DIM);
  let hasAny = false;
  for (let i = 0; i < 21; i++) {
    if (pts[i][0] !== 0 || pts[i][1] !== 0 || pts[i][2] !== 0) {
      hasAny = true;
      break;
    }
  }
  if (!hasAny) return { feat, scale: 0 };

  const wx = pts[WRIST][0];
  const wy = pts[WRIST][1];
  const wz = pts[WRIST][2];

  const rel: number[][] = new Array(21);
  let scale = 0;
  for (let i = 0; i < 21; i++) {
    const rx = pts[i][0] - wx;
    const ry = pts[i][1] - wy;
    const rz = pts[i][2] - wz;
    rel[i] = [rx, ry, rz];
    const d = norm3(rx, ry, rz);
    if (d > scale) scale = d;
  }
  if (scale < 1e-6) scale = 1;

  const norm: number[][] = new Array(21);
  let cursor = 0;
  for (let i = 0; i < 21; i++) {
    const nx = rel[i][0] / scale;
    const ny = rel[i][1] / scale;
    const nz = rel[i][2] / scale;
    norm[i] = [nx, ny, nz];
    feat[cursor++] = nx;
    feat[cursor++] = ny;
    feat[cursor++] = nz;
  }

  // hand_flags (3)
  feat[cursor++] = 1.0;
  feat[cursor++] = handedCode === 1 ? 1.0 : 0.0;
  feat[cursor++] = handedCode === 2 ? 1.0 : 0.0;

  // wrist_dists (9)
  for (const idx of WRIST_DIST_IDX) {
    feat[cursor++] = norm3(norm[idx][0], norm[idx][1], norm[idx][2]);
  }

  // tip_dists (7)
  for (const [ti, tj] of ADJ_TIPS) {
    feat[cursor++] = norm3(
      norm[ti][0] - norm[tj][0],
      norm[ti][1] - norm[tj][1],
      norm[ti][2] - norm[tj][2],
    );
  }

  // angles (10)
  for (const [a, b, c] of ANGLE_TRIPLES) {
    feat[cursor++] = cosineAngle(norm[a], norm[b], norm[c]);
  }

  // orientation (3)
  const oLen = norm3(norm[9][0], norm[9][1], norm[9][2]);
  if (oLen > 1e-6) {
    feat[cursor++] = norm[9][0] / oLen;
    feat[cursor++] = norm[9][1] / oLen;
    feat[cursor++] = norm[9][2] / oLen;
  } else {
    feat[cursor++] = norm[9][0];
    feat[cursor++] = norm[9][1];
    feat[cursor++] = norm[9][2];
  }

  return { feat, scale };
}

/**
 * Drop low-confidence, tiny/out-of-frame, or duplicate overlapping hand detections.
 * Exact port of SignSence app.py `filter_valid_hands`.
 */
export function filterValidHands(
  rawHands: Landmark3D[][] | undefined,
  rawHandedness: HandednessCategory[][] | undefined,
  minScore = 0.45,
  minSpan = 0.04,
  dedupDist = 0.03,
): FilteredHands {
  if (!rawHands || rawHands.length === 0) return { hands: [], handedness: [] };

  const candidates: Array<{
    score: number;
    cx: number;
    cy: number;
    lms: Landmark3D[];
    handed: HandednessCategory[];
  }> = [];

  for (let i = 0; i < rawHands.length; i++) {
    const lms = rawHands[i];
    const handed = rawHandedness?.[i] ?? [];
    const score = handed.length > 0 ? handed[0].score : 1.0;
    if (score < minScore) continue;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let sumX = 0;
    let sumY = 0;
    for (const pt of lms) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
      sumX += pt.x;
      sumY += pt.y;
    }
    const span = Math.max(maxX - minX, maxY - minY);
    if (span < minSpan) continue;
    const cx = sumX / lms.length;
    const cy = sumY / lms.length;
    if (cx < -0.05 || cx > 1.05 || cy < -0.05 || cy > 1.05) continue;

    candidates.push({ score, cx, cy, lms, handed });
  }

  candidates.sort((a, b) => b.score - a.score);

  const keptHands: Landmark3D[][] = [];
  const keptHanded: HandednessCategory[][] = [];
  const keptCenters: Array<[number, number]> = [];

  for (const c of candidates) {
    const dup = keptCenters.some(([kx, ky]) => Math.hypot(c.cx - kx, c.cy - ky) < dedupDist);
    if (dup) continue;
    keptCenters.push([c.cx, c.cy]);
    keptHands.push(c.lms);
    keptHanded.push(c.handed);
  }

  return { hands: keptHands, handedness: keptHanded };
}

/**
 * Extract exact 197-D aspect-corrected geometric feature vector matching SignSence app.py.
 */
export function extractLandmarkFeatures(
  hands: Landmark3D[][],
  handedness: HandednessCategory[][],
  frameWidth: number,
  frameHeight: number,
): Float32Array {
  const out = new Float32Array(TOTAL_LANDMARK_FEAT_DIM);
  if (hands.length === 0) return out;

  const aspect = frameHeight > 0 ? frameWidth / frameHeight : 1.0;
  const nHands = Math.min(hands.length, 2);

  // Sort left-to-right by wrist x, matching app.py
  const order = Array.from({ length: nHands }, (_, i) => i).sort(
    (a, b) => hands[a][0].x - hands[b][0].x,
  );

  const coords: number[][][] = [
    Array.from({ length: 21 }, () => [0, 0, 0]),
    Array.from({ length: 21 }, () => [0, 0, 0]),
  ];
  const handedCodes: [number, number] = [0, 0];

  for (let slot = 0; slot < nHands; slot++) {
    const hIdx = order[slot];
    const lms = hands[hIdx];
    for (let i = 0; i < 21; i++) {
      coords[slot][i] = [lms[i].x * aspect, lms[i].y, lms[i].z * aspect];
    }
    const hInfo = handedness[hIdx];
    if (hInfo && hInfo.length > 0) {
      handedCodes[slot] = hInfo[0].categoryName === 'Left' ? 1 : 2;
    }
  }

  const h0 = singleHandFeatures(coords[0], handedCodes[0]);
  const h1 = singleHandFeatures(coords[1], handedCodes[1]);

  out.set(h0.feat, 0);
  out.set(h1.feat, HAND_FEAT_DIM);

  const crossOff = HAND_FEAT_DIM * 2;
  out[crossOff] = nHands / 2.0;

  if (nHands >= 2 && h0.scale > 0 && h1.scale > 0) {
    const meanScale = 0.5 * (h0.scale + h1.scale);
    const wdx = (coords[1][WRIST][0] - coords[0][WRIST][0]) / meanScale;
    const wdy = (coords[1][WRIST][1] - coords[0][WRIST][1]) / meanScale;
    const wdz = (coords[1][WRIST][2] - coords[0][WRIST][2]) / meanScale;
    out[crossOff + 1] = wdx;
    out[crossOff + 2] = wdy;
    out[crossOff + 3] = wdz;
    out[crossOff + 4] = norm3(wdx, wdy, wdz);
    out[crossOff + 5] =
      norm3(
        coords[1][8][0] - coords[0][8][0],
        coords[1][8][1] - coords[0][8][1],
        coords[1][8][2] - coords[0][8][2],
      ) / meanScale;
    out[crossOff + 6] =
      norm3(
        coords[1][4][0] - coords[0][4][0],
        coords[1][4][1] - coords[0][4][1],
        coords[1][4][2] - coords[0][4][2],
      ) / meanScale;
  }

  return out;
}

/**
 * Square bounding box around all detected hands, matching SignSence app.py `compute_hand_crop_box`.
 */
export function computeHandCropBox(
  hands: Landmark3D[][],
  frameWidth: number,
  frameHeight: number,
  padRatio?: number,
): CropBox | null {
  if (hands.length === 0) return null;
  const effPad = padRatio ?? (hands.length >= 2 ? 0.35 : 0.55);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const hand of hands) {
    for (const lm of hand) {
      const px = lm.x * frameWidth;
      const py = lm.y * frameHeight;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
  }

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const side = Math.max(maxX - minX, maxY - minY, 64) * (1 + 2 * effPad);
  const half = 0.5 * side;

  return {
    x1: Math.max(0, Math.round(cx - half)),
    y1: Math.max(0, Math.round(cy - half)),
    x2: Math.min(frameWidth, Math.round(cx + half)),
    y2: Math.min(frameHeight, Math.round(cy + half)),
  };
}

export function applyHandCountMask(probs: Float32Array, nHands: number): Float32Array {
  if (probs.length !== CLASS_NAMES.length || nHands <= 0) return probs;
  const mask = nHands >= 2 ? TWO_HAND_MASK : ONE_HAND_MASK;
  const out = new Float32Array(probs.length);
  let total = 0;
  for (let i = 0; i < probs.length; i++) {
    const v = probs[i] * mask[i];
    out[i] = v;
    total += v;
  }
  if (total > 1e-12) {
    for (let i = 0; i < out.length; i++) out[i] /= total;
    return out;
  }
  let count = 0;
  for (let i = 0; i < mask.length; i++) count += mask[i];
  if (count > 0) {
    for (let i = 0; i < out.length; i++) out[i] = mask[i] / count;
  }
  return out;
}

/**
 * Adaptive confidence-weighted fusion of Landmark MLP and MobileNetV2 probabilities.
 * Exact port of SignSence app.py `HybridPredictor.fuse_probabilities`.
 */
export function fuseProbabilities(
  lmProbsRaw: Float32Array,
  cnnProbsRaw: Float32Array,
  nHands: number,
  landmarkWeight = 0.72,
): Float32Array {
  const lmProbs = applyHandCountMask(lmProbsRaw, nHands);
  const cnnProbs = applyHandCountMask(cnnProbsRaw, nHands);

  let lmConf = 0;
  let cnnConf = 0;
  let cnnTop = 0;
  for (let i = 0; i < lmProbs.length; i++) {
    if (lmProbs[i] > lmConf) lmConf = lmProbs[i];
    if (cnnProbs[i] > cnnConf) {
      cnnConf = cnnProbs[i];
      cnnTop = i;
    }
  }

  let baseLm = landmarkWeight;
  if (nHands >= 2) {
    baseLm = 0.65;
  } else if (OVERLAP_INDICES.has(cnnTop) && cnnConf >= 0.45) {
    baseLm = 0.30;
  }

  const wLm = baseLm * Math.max(lmConf, 0.05);
  const wCnn = (1 - baseLm) * Math.max(cnnConf, 0.05);
  const sumW = wLm + wCnn;

  const fused = new Float32Array(lmProbs.length);
  for (let i = 0; i < lmProbs.length; i++) {
    fused[i] = (wLm * lmProbs[i] + wCnn * cnnProbs[i]) / sumW;
  }
  return applyHandCountMask(fused, nHands);
}
