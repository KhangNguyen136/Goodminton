/** Small 3x3 / symmetric linear algebra helpers (internal, not exported from index). */
import type { Mat3 } from './geometry';

/** Eigenvalues/vectors of a symmetric matrix by cyclic Jacobi. Columns of V are vectors. */
export function jacobiEigen(S: number[][]): { values: number[]; V: number[][] } {
  const n = S.length;
  const A = S.map((r) => r.slice());
  const V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
  const at = (M: number[][], i: number, j: number): number => (M[i] as number[])[j] as number;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += at(A, i, j) ** 2;
    if (off < 1e-300) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = at(A, p, q);
        if (apq === 0) continue;
        const theta = (at(A, q, q) - at(A, p, p)) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = at(A, k, p);
          const akq = at(A, k, q);
          (A[k] as number[])[p] = c * akp - s * akq;
          (A[k] as number[])[q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = at(A, p, k);
          const aqk = at(A, q, k);
          (A[p] as number[])[k] = c * apk - s * aqk;
          (A[q] as number[])[k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = at(V, k, p);
          const vkq = at(V, k, q);
          (V[k] as number[])[p] = c * vkp - s * vkq;
          (V[k] as number[])[q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: A.map((_, i) => at(A, i, i)), V };
}

export function matMul(A: Mat3, B: Mat3): Mat3 {
  return [0, 1, 2].map((i) =>
    [0, 1, 2].map((j) => {
      let s = 0;
      for (let k = 0; k < 3; k++) s += (A[i] as number[])[k]! * (B[k] as number[])[j]!;
      return s;
    }),
  );
}

export function inv3(M: Mat3): Mat3 {
  const [[a, b, c], [d, e, f], [g, h, i]] = M as [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || det === 0) throw new Error('matrix is singular');
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}
