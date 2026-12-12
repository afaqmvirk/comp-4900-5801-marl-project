// Shared by the replay simulator, renderer, and rule checks.
export function touchesCell(a, b, x, y) {
  let lo = 0, hi = 1;
  for (const [start, end, min, max] of [[a[0], b[0], x - .5, x + .5], [a[1], b[1], y - .5, y + .5]]) {
    const d = end - start;
    if (Math.abs(d) < 1e-9) { if (start < min || start > max) return false; }
    else { const p = (min - start) / d, q = (max - start) / d; lo = Math.max(lo, Math.min(p, q)); hi = Math.min(hi, Math.max(p, q)); }
    if (lo > hi) return false;
  }
  return true;
}
export function clearLine(a, b, hazards, includeTarget = false) {
  return !hazards.some(([x, y]) => (includeTarget || b[0] !== x || b[1] !== y) && touchesCell(a, b, x, y));
}
export function canContact(a, b, hazards = [], range = 6) {
  return Math.abs(a[0] - b[0]) <= range && Math.abs(a[1] - b[1]) <= range && clearLine(a, b, hazards, true);
}
export function visibleCells(position, direction, width, height, hazards, range = 4) {
  const result = [position]; const [dx, dy] = direction;
  for (let f = 1; f <= range; f++) for (let l = -f; l <= f; l++) {
    const p = [position[0] + dx * f - dy * l, position[1] + dy * f + dx * l];
    if (p[0] >= 0 && p[0] < width && p[1] >= 0 && p[1] < height && clearLine(position, p, hazards)) result.push(p);
  }
  return result;
}
export const directions = [[0, 1], [1, 0], [0, -1], [-1, 0]];
export const key = p => `${p[0]},${p[1]}`;
