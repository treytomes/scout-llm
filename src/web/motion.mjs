export function motion(before, after, intent) {
  const oldX = before[0];
  const oldY = before[1];
  const oldFacing = before[2];
  const newX = after[0];
  const newY = after[1];
  const newFacing = after[2];

  const forwardByHeading = [
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, 0]
  ];

  const rightByHeading = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1]
  ];

  const deltaX = newX - oldX;
  const deltaY = newY - oldY;

  const forwardVector = forwardByHeading[oldFacing];
  const rightVector = rightByHeading[oldFacing];

  const forward = deltaX * forwardVector[0] + deltaY * forwardVector[1];
  const right = deltaX * rightVector[0] + deltaY * rightVector[1];

  let turn = newFacing - oldFacing;
  if (turn > 1) {
    turn -= 4;
  } else if (turn < -1) {
    turn += 4;
  }

  return Object.freeze({
    intent: intent,
    forward: forward === 0 ? 0 : forward,
    right: right === 0 ? 0 : right,
    turn: turn === 0 ? 0 : turn
  });
}