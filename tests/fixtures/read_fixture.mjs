import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const require = createRequire(resolve("package.json"));
const { readUIMessageStream, uiMessageChunkSchema } = require(process.argv[2] ?? "ai");

export async function readFixture(filename, onError) {
  const frames = readFileSync(new URL(filename, import.meta.url), "utf8")
    .trimEnd()
    .split("\n\n");
  if (frames.pop() !== "data: [DONE]") throw new Error("Missing [DONE]");
  const schema = uiMessageChunkSchema();
  const stream = new ReadableStream({
    async start(controller) {
      for (const frame of frames) {
        const result = await schema.validate(JSON.parse(frame.replace(/^data: /, "")));
        if (!result.success) throw result.error;
        controller.enqueue(result.value);
      }
      controller.close();
    },
  });
  return readUIMessageStream({ stream, onError });
}
