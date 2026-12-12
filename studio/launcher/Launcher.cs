// Piano Notes Studio.exe — starts the app (python studio\start.py) without a console window.
// Built by launcher\build.ps1 with the C# compiler that ships with Windows (.NET Framework 4).
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        string studio = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string start = Path.Combine(studio, "start.py");
        if (!File.Exists(start))
        {
            Fail("start.py was not found next to the app.\n\nKeep \"Piano Notes Studio.exe\" in the studio folder of the project.");
            return 1;
        }
        if (!File.Exists(Path.Combine(studio, "web", "dist", "index.html")))
        {
            Fail("The app's interface is not built yet.\n\nRun launcher\\build.ps1 in the studio folder.");
            return 1;
        }
        string python = Config.Python;
        if (!File.Exists(python)) python = "pythonw.exe";  // fall back to PATH
        var info = new ProcessStartInfo
        {
            FileName = python,
            Arguments = Quote(start) + (args.Length > 0 ? " " + string.Join(" ", Array.ConvertAll(args, Quote)) : ""),
            WorkingDirectory = studio,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        try
        {
            Process.Start(info);
            return 0;
        }
        catch (Exception error)
        {
            Fail("Python could not be started (" + python + ").\n\n" + error.Message +
                 "\n\nInstall Python or rebuild the launcher with launcher\\build.ps1.");
            return 1;
        }
    }

    static string Quote(string value)
    {
        return "\"" + value.Replace("\"", "\\\"") + "\"";
    }

    static void Fail(string message)
    {
        MessageBox.Show(message, "Piano Notes Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}
