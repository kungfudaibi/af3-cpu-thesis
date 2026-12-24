import { tool } from "@opencode-ai/plugin"
import { runBroker } from "../lib/broker"

export default tool({
  description: "Run your own synthetic CPU experiment on BW1100 in the pinned JAX or PyTorch container. Provide a small Python program and report measured results.",
  args: {
    runtime: tool.schema.enum(["jax", "torch"]),
    question: tool.schema.string(),
    why: tool.schema.string(),
    gate: tool.schema.string(),
    program: tool.schema.string(),
  },
  async execute(args) {
    return await runBroker(args)
  },
})
