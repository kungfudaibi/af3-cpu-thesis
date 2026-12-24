import { tool } from "@opencode-ai/plugin"
import { runBroker } from "../lib/broker"

export default tool({
  description: "Run the verified native AF3 profiling entry on BW1100 for a known input. Use it when your research question needs a full JAX or xfold profile. Only available in sessions started with native profiles enabled. It can take several minutes.",
  args: {
    runtime: tool.schema.enum(["jax", "torch"]),
    case: tool.schema.enum(["2jo9", "1tce"]),
    question: tool.schema.string(),
    why: tool.schema.string(),
    gate: tool.schema.string(),
  },
  async execute(args) {
    return await runBroker(args)
  },
})
