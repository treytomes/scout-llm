// Each ray runs from the hand row outward. Show the blocker, never what is behind it.
export function crop(board, x, y, facing) {
  const [dx, dy] = [[0, -1], [1, 0], [0, 1], [-1, 0]][facing];
  const view = Array.from({length: 4}, () => Array(4).fill('fog'));
  for (let side = -1; side <= 2; side++) {
    for (let ahead = 0; ahead < 4; ahead++) {
      const cell = board[y + ahead * dy + side * dx]?.[x + ahead * dx - side * dy];
      if (cell === undefined) break;
      view[3 - ahead][1 + side] = cell;
      if (cell === 'wall' || cell === 'box') break;
    }
  }
  return view;
}
