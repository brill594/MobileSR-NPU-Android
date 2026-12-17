package com.tumuyan.ncnn.realsr;

import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * 图像处理器类，负责管理后台任务、进程执行以及常驻推理引擎（Daemon）。
 * 对于单图 realsr-ncnn / mnnsr-ncnn 任务，保持推理进程常驻内存，复用已加载的
 * 模型权重、Vulkan/OpenCL 管线缓存以及 NPU (QNN/NNAPI) 会话，避免每次重复冷启动。
 */
public class ImageProcessor {
    private static final String TAG = "ImageProcessor";
    private final ExecutorService executorService;
    private Process currentProcess;
    private Future<?> currentTask;
    private volatile boolean taskCancelled;

    // Resident daemon state
    private Process daemonProcess;
    private OutputStream daemonStdin;
    private BufferedReader daemonStdout;
    private String daemonKey;
    private String daemonWorkingDir;

    public interface ProcessCallback {
        void onProgress(String line);
        void onCompleted(String result, boolean success);
        void onError(String error);
    }

    public ImageProcessor() {
        this.executorService = Executors.newSingleThreadExecutor();
    }

    public void executeCommand(String command, String workingDir, ProcessCallback callback) {
        cancelCurrentTask();
        taskCancelled = false;

        currentTask = executorService.submit(() -> {
            runCommandDispatch(command, workingDir, callback);
        });
    }

    private static class ParsedDaemonTask {
        String exe;
        String inputPath;
        String outputPath;
        String daemonArgs;
        String key;
        String postShellCmd; // optional chained command (e.g. auto-save)
    }

    /**
     * Checks if the command can be served by a resident daemon (`realsr-ncnn -D` or `mnnsr-ncnn -D`).
     */
    private ParsedDaemonTask tryParseDaemonTask(String fullCmd, String workingDir) {
        if (fullCmd == null) return null;
        String primary = fullCmd.trim();
        String postCmd = null;
        int semiIdx = primary.indexOf(';');
        if (semiIdx >= 0) {
            postCmd = primary.substring(semiIdx + 1).trim();
            primary = primary.substring(0, semiIdx).trim();
            if (postCmd.isEmpty()) postCmd = null;
        }
        // Reject complex shell syntax in primary command
        if (primary.contains("|") || primary.contains("&&") || primary.contains(">") || primary.contains("<")) {
            return null;
        }
        if (!(primary.startsWith("./realsr-ncnn ") || primary.startsWith("./mnnsr-ncnn "))) {
            return null;
        }

        List<String> tokens = splitArgs(primary);
        if (tokens.size() < 5) return null;

        String exe = tokens.get(0);
        String inPath = null;
        String outPath = null;
        StringBuilder optBuilder = new StringBuilder();
        for (int i = 1; i < tokens.size(); i++) {
            String tok = tokens.get(i);
            if ("-i".equals(tok) && i + 1 < tokens.size()) {
                inPath = tokens.get(++i);
            } else if ("-o".equals(tok) && i + 1 < tokens.size()) {
                outPath = tokens.get(++i);
            } else if ("-c".equals(tok) && exe.startsWith("./realsr-ncnn")) {
                // benchmark check flag uses batch path
                return null;
            } else if ("-p".equals(tok) || "-k".equals(tok)) {
                return null;
            } else {
                optBuilder.append(' ').append(tok);
            }
        }
        if (inPath == null || outPath == null) return null;

        // Only use resident daemon for single-file inputs (directories stay in batch CLI mode)
        File inFile = inPath.startsWith("/") ? new File(inPath) : new File(workingDir, inPath);
        if (inFile.isDirectory()) return null;

        ParsedDaemonTask task = new ParsedDaemonTask();
        task.exe = exe;
        task.inputPath = inPath;
        task.outputPath = outPath;
        task.daemonArgs = optBuilder.toString().trim();
        task.key = workingDir + "|" + exe + "|" + task.daemonArgs;
        task.postShellCmd = postCmd;
        return task;
    }

    private static List<String> splitArgs(String cmd) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < cmd.length(); i++) {
            char c = cmd.charAt(i);
            if (c == '\'' && !inDouble) {
                inSingle = !inSingle;
            } else if (c == '"' && !inSingle) {
                inDouble = !inDouble;
            } else if (Character.isWhitespace(c) && !inSingle && !inDouble) {
                if (cur.length() > 0) {
                    out.add(cur.toString());
                    cur.setLength(0);
                }
            } else {
                cur.append(c);
            }
        }
        if (cur.length() > 0) out.add(cur.toString());
        return out;
    }

    private void runCommandDispatch(String command, String workingDir, ProcessCallback callback) {
        ParsedDaemonTask daemonTask = tryParseDaemonTask(command, workingDir);
        if (daemonTask != null) {
            if (runViaResidentDaemon(daemonTask, workingDir, callback)) {
                return;
            }
            if (taskCancelled) return;
            Log.w(TAG, "Resident daemon fallback to one-shot shell execution");
        }
        runProcess(command, workingDir, callback);
    }

    private synchronized void stopDaemonLocked() {
        if (daemonProcess != null) {
            try {
                if (daemonStdin != null) {
                    daemonStdin.write("QUIT\n".getBytes(StandardCharsets.UTF_8));
                    daemonStdin.flush();
                    daemonStdin.close();
                }
            } catch (Exception ignored) {
            }
            try {
                daemonProcess.destroy();
            } catch (Exception ignored) {
            }
            daemonProcess = null;
            daemonStdin = null;
            daemonStdout = null;
            daemonKey = null;
            daemonWorkingDir = null;
        }
    }

    private boolean isDaemonAlive() {
        Process p;
        synchronized (this) {
            p = daemonProcess;
        }
        if (p == null) return false;
        try {
            p.exitValue();
            return false;
        } catch (IllegalThreadStateException e) {
            return true;
        }
    }

    private boolean startDaemon(ParsedDaemonTask task, String workingDir, ProcessCallback callback, StringBuilder logOut) {
        stopDaemonLocked();
        try {
            List<String> argv = new ArrayList<>();
            argv.add(new File(workingDir, task.exe.replaceFirst("^\\./", "")).getAbsolutePath());
            argv.add("-D");
            if (!task.daemonArgs.isEmpty()) {
                argv.addAll(splitArgs(task.daemonArgs));
            }

            ProcessBuilder pb = new ProcessBuilder(argv);
            pb.directory(new File(workingDir));
            pb.redirectErrorStream(true);
            pb.environment().put("LD_LIBRARY_PATH", workingDir);
            pb.environment().put("ADSP_LIBRARY_PATH",
                    workingDir + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp");

            Log.i(TAG, "Starting resident daemon: " + argv);
            Process p = pb.start();
            OutputStream stdin = p.getOutputStream();
            BufferedReader reader = new BufferedReader(new InputStreamReader(p.getInputStream()));

            synchronized (this) {
                daemonProcess = p;
                daemonStdin = stdin;
                daemonStdout = reader;
                daemonKey = task.key;
                daemonWorkingDir = workingDir;
            }

            String line;
            boolean ready = false;
            while ((line = reader.readLine()) != null) {
                if (Thread.currentThread().isInterrupted() || taskCancelled) {
                    stopDaemonLocked();
                    return false;
                }
                if ("READY".equals(line.trim())) {
                    ready = true;
                    break;
                }
                if (shouldFilterLine(line)) continue;
                Log.d(TAG, "[daemon-init] " + line);
                callback.onProgress(line);
                logOut.append(line).append('\n');
            }
            if (!ready) {
                stopDaemonLocked();
                return false;
            }
            return true;
        } catch (Exception e) {
            Log.e(TAG, "Failed to start resident daemon", e);
            stopDaemonLocked();
            return false;
        }
    }

    private boolean runViaResidentDaemon(ParsedDaemonTask task, String workingDir, ProcessCallback callback) {
        StringBuilder resultBuilder = new StringBuilder();
        boolean success = false;
        try {
            boolean needStart;
            synchronized (this) {
                needStart = (daemonProcess == null) || !task.key.equals(daemonKey)
                        || !workingDir.equals(daemonWorkingDir) || !isDaemonAlive();
            }
            if (needStart) {
                if (!startDaemon(task, workingDir, callback, resultBuilder)) {
                    return false;
                }
            } else {
                String reuseMsg = "[Resident Engine] Reusing warm model session";
                callback.onProgress(reuseMsg);
                resultBuilder.append(reuseMsg).append('\n');
            }

            OutputStream stdin;
            BufferedReader reader;
            synchronized (this) {
                stdin = daemonStdin;
                reader = daemonStdout;
            }
            if (stdin == null || reader == null) return false;

            String req = "PROCESS " + task.inputPath + "\t" + task.outputPath + "\n";
            stdin.write(req.getBytes(StandardCharsets.UTF_8));
            stdin.flush();

            String line;
            boolean gotDone = false;
            while ((line = reader.readLine()) != null) {
                if (Thread.currentThread().isInterrupted() || taskCancelled) {
                    throw new InterruptedException("Task interrupted");
                }
                if (line.startsWith("TASK_DONE ")) {
                    String[] parts = line.split("\\s+");
                    success = parts.length >= 2 && "0".equals(parts[1]);
                    gotDone = true;
                    break;
                }
                if (shouldFilterLine(line)) continue;
                Log.d(TAG, line);
                callback.onProgress(line);
                resultBuilder.append(line).append('\n');
            }

            if (!gotDone) {
                stopDaemonLocked();
                return false;
            }

            // Run chained post command (e.g. auto-save magick export) if requested
            if (success && task.postShellCmd != null && !task.postShellCmd.isEmpty()) {
                success = runOneShotShell(task.postShellCmd, workingDir, callback, resultBuilder);
            }

            if (!taskCancelled) {
                callback.onCompleted(resultBuilder.toString(), success);
            }
            return true;
        } catch (InterruptedException | InterruptedIOException e) {
            Log.w(TAG, "Resident daemon task cancelled");
            stopDaemonLocked();
            callback.onError("Task cancelled");
            return true;
        } catch (IOException e) {
            Log.w(TAG, "Resident daemon IO error, resetting daemon", e);
            stopDaemonLocked();
            return false;
        }
    }

    private boolean shouldFilterLine(String line) {
        if (line.contains("unused DT entry")) return true;
        if (line.startsWith("CPU Group:")) return true;
        if (line.startsWith("(last_midr")) return true;
        if (line.startsWith("Error tunning info")) return true;
        return false;
    }

    private boolean runOneShotShell(String command, String workingDir, ProcessCallback callback, StringBuilder resultBuilder)
            throws IOException, InterruptedException {
        ProcessBuilder processBuilder = new ProcessBuilder("sh");
        processBuilder.directory(new File(workingDir));
        processBuilder.redirectErrorStream(true);

        synchronized (this) {
            currentProcess = processBuilder.start();
        }

        try {
            OutputStream os = currentProcess.getOutputStream();
            String setupCmd = "cd " + workingDir
                    + "; chmod +x *ncnn 2>/dev/null"
                    + "; export LD_LIBRARY_PATH=" + workingDir
                    + "; export ADSP_LIBRARY_PATH=\"" + workingDir + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\";\n";
            os.write(setupCmd.getBytes(StandardCharsets.UTF_8));
            os.write((command + "\n").getBytes(StandardCharsets.UTF_8));
            os.write("exit\n".getBytes(StandardCharsets.UTF_8));
            os.flush();
            os.close();

            BufferedReader reader = new BufferedReader(new InputStreamReader(currentProcess.getInputStream()));
            String line;
            while ((line = reader.readLine()) != null) {
                if (Thread.currentThread().isInterrupted()) {
                    throw new InterruptedException("Task interrupted");
                }
                if (shouldFilterLine(line)) continue;
                Log.d(TAG, line);
                callback.onProgress(line);
                resultBuilder.append(line).append('\n');
            }
            int exitCode = currentProcess.waitFor();
            Log.d(TAG, "Process finished with exit code: " + exitCode);
            return exitCode == 0;
        } finally {
            synchronized (this) {
                if (currentProcess != null) {
                    currentProcess.destroy();
                    currentProcess = null;
                }
            }
        }
    }

    private void runProcess(String command, String workingDir, ProcessCallback callback) {
        StringBuilder resultBuilder = new StringBuilder();
        boolean success = false;
        try {
            Log.d(TAG, "Executing command: " + command);
            success = runOneShotShell(command, workingDir, callback, resultBuilder);
        } catch (InterruptedException e) {
            Log.w(TAG, "Process interrupted");
            callback.onError("Process interrupted");
        } catch (InterruptedIOException e) {
            Log.w(TAG, "Process stream closed by cancel, treating as normal cancellation");
            callback.onError("Task cancelled");
        } catch (Exception e) {
            Log.e(TAG, "Error executing process", e);
            callback.onError(e.getMessage());
        } finally {
            if (!taskCancelled) {
                callback.onCompleted(resultBuilder.toString(), success);
            }
        }
    }

    public void cancelCurrentTask() {
        taskCancelled = true;
        boolean wasRunning = (currentTask != null && !currentTask.isDone());
        if (wasRunning) {
            currentTask.cancel(true);
            // Only kill resident daemon if a task was actively running inside it
            stopDaemonLocked();
        }
        synchronized (this) {
            if (currentProcess != null) {
                currentProcess.destroy();
                currentProcess = null;
            }
        }
    }

    public void shutdown() {
        stopDaemonLocked();
        executorService.shutdownNow();
    }
}
