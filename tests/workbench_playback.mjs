import assert from "node:assert/strict";
import test from "node:test";
import { demonstration } from "../workbench/static/demo.js";
import { PlaybackClock } from "../workbench/static/scenes.js";

test("one real second advances one simulation second at 1×, including uneven paints", () => {
  const clock = new PlaybackClock();
  for (const rate of [0.25, 0.5, 1, 1.5, 2, 4]) {
    clock.reset(7, 0);
    clock.rate = rate;
    for (const ms of [3, 17, 52, 250, 751, 1000]) clock.advance(ms, 0.01);
    assert.ok(Math.abs(clock.step - (7 + 100 * rate)) < 1e-8);
  }
});

test("changing rate or pausing does not rescale previous time", () => {
  const clock = new PlaybackClock();
  clock.reset(100, 50);
  clock.advance(300, 0.02);
  assert.equal(clock.step, 112.5);
  clock.rate = 2;
  clock.reset(clock.step, 5300);
  clock.advance(5550, 0.02);
  assert.equal(clock.step, 137.5);
});

for (const [task, duration] of [
  ["singlelane", 335],
  ["moose", 460],
  ["fixed_circle_iwd", 1370],
]) {
  test(`${task} speed matches simulated travel for a full episode`, () => {
    const demo = demonstration();
    demo.setTask(task);
    const { step } = demo.frame();
    const { dt, scene } = demo.run;
    assert.equal(demo.frame().step, step);
    let row = demo.sample(0, step);
    for (let i = 1; i < duration; i++) {
      const prev = row;
      row = demo.sample(0, step + i);
      assert.equal(row.episode, prev.episode);
      const distance = Math.hypot(row.state[0] - prev.state[0], row.state[1] - prev.state[1]);
      const speed = (prev.diagnostics[0] + row.diagnostics[0]) / 2;
      assert.ok(Math.abs(distance / dt - speed) < 0.001);
      assert.equal(row.diagnostics[0], Math.hypot(row.state[3], row.state[4]));
    }
    if (scene.type === "lane_change") assert.equal(row.state[0], scene.finish_x);
    else assert.ok(Math.abs(row.state[0] - scene.radius) < 1e-8);
    assert.ok(row.outcome);
    const reset = demo.sample(0, step + duration);
    assert.equal(reset.episode_step, 1);
    assert.deepEqual(reset.trail, [reset.state.slice(0, 2)]);
  });
}
