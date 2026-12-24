import { spawn } from "node:child_process"

export function runBroker(args: Record<string, string>) {
  const python = process.env.AF3_RESEARCH_PYTHON
  const broker = process.env.AF3_RESEARCH_BROKER
  const budget = process.env.AF3_RESEARCH_BUDGET
  const directory = process.env.AF3_RESEARCH_DIRECTORY
  if (!python || !broker || !budget || !directory) throw new Error("Experiment broker is not configured")
  return new Promise<string>((resolve, reject) => {
    const child = spawn(python, [broker, directory, budget], { windowsHide: true })
    let result = ""
    let error = ""
    child.stdout.on("data", chunk => { result += chunk })
    child.stderr.on("data", chunk => { error += chunk })
    child.on("error", reject)
    child.on("close", code => {
      if (code === 0) resolve(result)
      else reject(new Error(`Experiment broker exited ${code}: ${error.slice(-1000)}`))
    })
    child.stdin.on("error", reject)
    child.stdin.end(JSON.stringify(args))
  })
}
