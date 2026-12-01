'use strict';

/**
 * Optional bridge to the `professional-video-editor` skill (Python package `pve`, folder
 * `professional-video-editor/` in this repository). It is OFF by default and never imported by the
 * existing pipeline: existing behaviour is unchanged unless a caller opts in.
 *
 * - No shell is used (execFile with an argument array), so file names are never interpreted.
 * - The source video is only read by the editor; the edited file is written to `outputPath`.
 * - Configure the interpreter with PVE_PYTHON (default: `python`, or `py` on Windows).
 */

const { execFile } = require('child_process');
const fs = require('fs');
const path = require('path');
const { promisify } = require('util');

const execFileAsync = promisify(execFile);

const PACKAGE_DIR = path.join(__dirname, '..', 'professional-video-editor');

function pythonCommand() {
  if (process.env.PVE_PYTHON) return { cmd: process.env.PVE_PYTHON, prefix: [] };
  return process.platform === 'win32' ? { cmd: 'py', prefix: ['-3'] } : { cmd: 'python3', prefix: [] };
}

function buildArgs(command, options = {}) {
  const { cmd, prefix } = pythonCommand();
  const args = [...prefix, '-m', 'pve', command];
  const push = (flag, value) => {
    if (value !== undefined && value !== null && value !== '') args.push(flag, String(value));
  };
  push('--project', options.projectDir);
  push('--profile', options.profile);
  push('--language', options.language);
  push('--model', options.model);
  push('--reference-profile', options.referenceProfile);
  push('--music', options.music);
  push('--output', options.outputPath);
  push('--overrides', options.overrides);
  for (const sfx of options.sfx || []) push('--sfx', sfx);
  if (options.draft) args.push('--draft');
  if (options.input) args.push(String(options.input));
  return { cmd, args };
}

function isInstalled() {
  return fs.existsSync(path.join(PACKAGE_DIR, 'pve', '__init__.py'));
}

/** Environment facts (GPU/NVENC/CUDA, models, ffmpeg filters) as reported by `pve doctor`. */
async function doctor() {
  const { cmd, args } = buildArgs('doctor');
  const { stdout } = await execFileAsync(cmd, args, { cwd: PACKAGE_DIR, maxBuffer: 8 * 1024 * 1024 });
  return JSON.parse(stdout);
}

/**
 * Edit a raw video end to end (analyse, plan, render, review, bounded fix loop).
 * @returns {Promise<{output: string, verdict: string, attempts: number, remaining: string[]}>}
 */
async function editVideo({ input, projectDir, outputPath, ...rest }) {
  if (!input || !projectDir) throw new Error('editVideo needs { input, projectDir }');
  if (path.resolve(input) === path.resolve(outputPath || '')) {
    throw new Error('refusing to write the edited video over its source file');
  }
  const { cmd, args } = buildArgs('auto', { input, projectDir, outputPath, ...rest });
  const { stdout } = await execFileAsync(cmd, args, {
    cwd: PACKAGE_DIR,
    maxBuffer: 64 * 1024 * 1024,
    timeout: rest.timeoutMs || 4 * 60 * 60 * 1000
  });
  const jsonStart = stdout.indexOf('{');
  return JSON.parse(stdout.slice(jsonStart));
}

module.exports = { isInstalled, doctor, editVideo, buildArgs, PACKAGE_DIR };
