using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("矿安天眼")]
[assembly: AssemblyProduct("矿安天眼")]
[assembly: AssemblyDescription("矿区影像分析工作台")]

internal static class Launcher
{
    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string script = Path.Combine(root, "deployment", "launchers", "workbench.ps1");
            if (!File.Exists(script))
                throw new FileNotFoundException("请将矿安天眼.exe 放在项目根目录，或为它创建快捷方式。");

            // Only fixed switches are passed to PowerShell, never arbitrary commands.
            string mode = "Desktop";
            string option = "";
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "-Mode" && i + 1 < args.Length &&
                    (args[i + 1] == "Desktop" || args[i + 1] == "Web"))
                    mode = args[++i];
                else if (args[i] == "-CheckOnly" && option == "")
                    option = " -CheckOnly";
                else
                    throw new ArgumentException("可用参数为 -Mode Desktop、-Mode Web 和 -CheckOnly。");
            }

            string system = Environment.SystemDirectory;
            string shell = Path.Combine(system, "WindowsPowerShell", "v1.0");
            var start = new ProcessStartInfo
            {
                FileName = Path.Combine(shell, "powershell.exe"),
                Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
                            script + "\" -Mode " + mode + option,
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardErrorEncoding = Encoding.Default
            };
            // Keep the Windows tools available even with an incomplete user PATH.
            start.EnvironmentVariables["PATH"] = system + ";" + shell + ";" + Environment.GetEnvironmentVariable("PATH");
            using (var process = Process.Start(start))
            {
                // Drain both streams without waiting for EOF from long-lived service children.
                process.BeginOutputReadLine();
                var error = process.StandardError.ReadToEndAsync();
                while (!process.WaitForExit(1000)) { }
                if (process.ExitCode == 0)
                    return 0;

                string detail = error.Wait(1000) ? error.Result.Trim() : "";
                if (detail.Length > 600)
                    detail = detail.Substring(0, 600);
                throw new InvalidOperationException("启动检查未通过，请查看项目目录下的 cache\\launcher 日志。\n\n" + detail);
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "矿安天眼", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
