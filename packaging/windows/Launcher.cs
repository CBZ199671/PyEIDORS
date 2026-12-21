using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using Forms = System.Windows.Forms;

[assembly: AssemblyTitle("PyEIDORS")]
[assembly: AssemblyProduct("PyEIDORS 1.5")]
[assembly: AssemblyVersion("1.5.0.0")]
[assembly: AssemblyFileVersion("1.5.0.0")]

public sealed class Launcher
{
    readonly string root = Path.GetDirectoryName(typeof(Launcher).Assembly.Location);
    readonly StringBuilder log = new StringBuilder();
    readonly string configDir;
    public readonly Window Window;
    string parent, archive = "", result = "";
    bool zh = false;
    bool busy, hostTab;
    int plane, stop;
    string Text(string cn, string en) { return zh ? cn : en; }
    T Get<T>(string key) where T : FrameworkElement { return (T)Window.FindName(key); }
    Button Btn(string key) { return Get<Button>(key); }
    void Label(string key, string cn, string en) { Get<TextBlock>(key).Text = Text(cn,en); }
    void Caption(string key, string cn, string en) { Get<ContentControl>(key).Content = Text(cn,en); }
    string FileAt(string path) { return Path.Combine(root,path); }
    static string Quote(string value)
    {
        if (value.Contains("\"")) throw new ArgumentException("Unexpected quote in path.");
        return "\"" + value + (value.EndsWith("\\") ? "\\" : "") + "\"";
    }
    public Launcher()
    {
        using (var stream = typeof(Launcher).Assembly.GetManifestResourceStream("Launcher.xaml"))
            Window = (Window)XamlReader.Load(stream);
        Window.MaxHeight = Math.Max(505, SystemParameters.WorkArea.Height-12);
        parent = FileAt("results");
        configDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"PyEIDORS","1.5","connection");
        Btn("Language").Click += delegate { zh=!zh; Localize(); };
        Btn("Experiment").Click += delegate { SelectTab(false); };
        Btn("Host").Click += delegate { SelectTab(true); };
        Btn("ChooseSource").Click += delegate {
            string s = Folder(Text("选择此实验解压后的 Data 目录","Select the matching EitHost Data directory"));
            if (s==null) return;
            if (!Directory.Exists(Path.Combine(s,"runs"))) {
                Notify(Text("请选择包含 runs 的 Data 目录。","Select the Data directory containing runs.")); return;
            }
            archive=s; Locations();
        };
        Btn("ResetSource").Click += delegate { archive=""; Locations(); };
        Btn("OutputChooser").Click += delegate {
            string s=Folder(Text("选择结果的上级目录","Select the output parent folder"));
            if (s!=null) { parent=s; Locations(); }
        };
        Btn("Run").Click += delegate { RunImage(); };
        Btn("Preview").Click += delegate { Open(FileAt(@"preview\index.html")); };
        Btn("Manual").Click += delegate { Open(FileAt(zh ? @"docs\manual.zh-CN.html" : @"docs\manual.html")); };
        Btn("Demos").Click += delegate { RunDemos(); };
        Btn("Guide").Click += delegate { Open(FileAt(zh ? @"docs\start.zh-CN.html" : @"docs\start.html")); };
        Btn("OpenResult").Click += delegate { Open(Path.Combine(result,"index.html")); };
        Btn("OpenFolder").Click += delegate { Open(result); };
        Get<TextBox>("PackageRoot").Text=root;
        Btn("CopyRoot").Click += delegate {
            try { Clipboard.SetText(root); Status(Text("路径已复制，可粘贴到 EitHost 的目录选择框。","Path copied. Paste it into the EitHost folder dialog."),0); }
            catch(Exception ex) { Notify(ex.Message); }
        };
        Btn("PrepareHost").Click += delegate { Prepare(); };
        Btn("HostConfig").Click += delegate { Open(configDir); };
        Btn("LaunchHost").Click += delegate { StartHost(); };
        Btn("Details").Click += delegate { ShowLog(); };
        Get<ComboBox>("Mode").SelectionChanged += delegate { UpdateOptions(); };
        Get<TextBox>("Round").TextChanged += delegate { UpdateOptions(); };
        Window.Closing += (s,e) => { if (busy) { e.Cancel=true; Notify(Text("请等待当前任务结束。","Wait until the current task completes.")); } };
        Btn("Preview").IsEnabled = File.Exists(FileAt(@"preview\index.html"));
        Localize();
    }
    void Localize()
    {
        Label("AppSubtitle","电阻抗成像","Electrical impedance tomography");
        Caption("Language","English","中文");
        Caption("Guide","使用指南","Quick start");
        Caption("Manual","技术手册","Manual");
        Caption("Demos","开发示例","API demos");
        Btn("Demos").ToolTip=Text("用内置数据运行二维、时序、伪三维、三维与 JSON 示例。","Run 2D, streaming, pseudo-3D, 3D and JSON examples on bundled data.");
        Caption("Experiment","成像重构","Reconstruction");
        Caption("Host","连接 EitHost","Connect EitHost");
        Label("ImageTitle","双平面实测数据","Dual-plane measurements");
        Label("Offline","本机 CPU  ·  离线运行","Local CPU  ·  Offline");
        Label("ViewCaption","重构方式","Reconstruction");
        Label("SliceCaption","显示层数","Layers");
        Caption("Pair","双平面二维与伪三维","Both 2D planes + 2.5D volume");
        Caption("Lower","下层二维  ·  EIT-01","Lower 2D plane  ·  EIT-01");
        Caption("Upper","上层二维  ·  EIT-02","Upper 2D plane  ·  EIT-02");
        Caption("ChooseSource","选择原始 Data","Select Data");
        Caption("ResetSource","用内置数据","Use example");
        Caption("Verify","核对第 549 轮","Verify cycle 549");
        Caption("ArchiveKriging","复现旧插值","Legacy Kriging");
        Get<CheckBox>("ArchiveKriging").ToolTip=Text("默认使用稳定三邻域插值。仅在需要对照历史结果时启用旧八邻域算法，插值层可能有斑点。","Stable three-site interpolation is the default. Use the original eight-site algorithm for archival comparisons only. It may produce speckled layers.");
        Label("GridInfo","16 电极  ·  208 通道  ·  2,650 单元","16 electrodes  ·  208 channels  ·  2,650 cells");
        Caption("OutputChooser","更改目录","Change folder");
        Label("ImageHelp","每次运行单独保存。切换到原始 Data 时，请选择与内置样例相同的实验。其他实验可通过 EitHost 或 Python 接口处理。",
              "Each run creates a new folder. Select Data for the original paired experiment. Use EitHost or the Python API for other experiments.");
        Caption("Preview","查看离线预览","Preview example");
        Caption("OpenResult","查看结果","View result");
        Caption("OpenFolder","打开目录","Open folder");
        Caption("Run","开始重构","Reconstruct");
        Caption("Details","运行日志","Show log");
        Label("HostTitle","在 EitHost 中选择后端","Choose the backend in EitHost");
        Label("HostHelp","打开 EitHost，在实时成像的「物理运行环境」选择 PyEIDORS 1.5 · Windows CPU。首次使用时选择下方文件夹，自检通过后会自动记住。无需先启动本程序或安装 Docker。",
            "In EitHost real-time settings, select PyEIDORS 1.5 · Windows CPU. Choose the folder below once. EitHost saves the selection after a self-test. No Docker or separate launcher is needed.");
        Caption("CopyRoot","复制路径","Copy path");
        Label("DirectInfo","使用容器时先启动 Docker Desktop，再选 docker-pyeidors-1.5。含镜像的便携包支持离线导入。请保留完整目录，换网格时为新实验选择独立的数据目录。",
            "For Docker, start Docker Desktop and choose docker-pyeidors-1.5. The edition with the image supports offline import. Keep this folder intact. Use a separate data folder when switching meshes.");
        Get<Expander>("Legacy").Header=Text("旧版 EitHost 兼容设置（WSL2）","Older EitHost versions (WSL2)");
        Label("DistroCaption","WSL 发行版名称（留空自动选择 Ubuntu）","WSL distribution (blank for Ubuntu)");
        Caption("PrepareHost","准备后端","Set up backend");
        Label("InstallInfo","仅旧版上位机需要此步骤。先启动 Docker Desktop 并启用 WSL2 Ubuntu 集成。Ubuntu 需要 Python 3.10 或更高版本。",
            "For older clients, start Docker Desktop with WSL2 Ubuntu integration. The distribution needs Python 3.10 or later.");
        Label("HostData","准备完成后选择 EitHost.App.exe。本入口只向所选程序传入独立的连接配置。",
            "After setup choose EitHost.App.exe. This compatibility shortcut passes a separate configuration to the selected process.");
        Caption("HostConfig","配置目录","Settings folder");
        Caption("LaunchHost","选择并启动 EitHost","Choose and start EitHost");
        Locations(); UpdateOptions(); SelectTab(hostTab);
    }
    void Locations()
    {
        var s=Get<TextBox>("Source");
        s.Text=archive.Length==0 ? Text("内置实测数据  ·  EitHost 图 6D","Included EitHost measurements  ·  Fig. 6D") : archive;
        s.ToolTip=s.Text;
        var t=Get<TextBlock>("Output");
        t.Text=Text("输出目录    ","Results    ")+parent;
        t.ToolTip=parent;
    }
    void UpdateOptions()
    {
        int i=Get<ComboBox>("Mode").SelectedIndex;
        Get<ComboBox>("Layers").IsEnabled=i==0;
        Get<CheckBox>("ArchiveKriging").IsEnabled=i==0;
        Label("RoundCaption",i==1?"目标轮次  116–549":"目标轮次  145–549",i==1?"Cycle  116–549":"Cycle  145–549");
        Get<CheckBox>("Verify").IsEnabled=Get<TextBox>("Round").Text=="549";
    }
    void SelectTab(bool isHost)
    {
        hostTab=isHost;
        Get<StackPanel>("HostPane").Visibility=isHost?Visibility.Visible:Visibility.Collapsed;
        Get<StackPanel>("ImagingPane").Visibility=isHost?Visibility.Collapsed:Visibility.Visible;
        foreach (var k in new[]{"Experiment","Host"}) {
            bool selected=(k=="Host")==isHost;
            Btn(k).Background=selected?new SolidColorBrush(Color.FromRgb(21,74,79)):Brushes.White;
            Btn(k).Foreground=selected?Brushes.White:new SolidColorBrush(Color.FromRgb(20,65,74));
        }
        RefreshControls();
        if (!busy && log.Length==0)
            Status(hostTab ? Text("直接在 EitHost 中选择此目录即可。","Select this folder in EitHost.")
                           : Text("已就绪，可直接计算内置样例。","Ready to run the included example."),0);
    }
    string Connection { get { return Path.Combine(configDir,"eithost.reconstruction.json"); } }
    void RefreshControls()
    {
        foreach (var k in new[]{"Run","Demos","OutputChooser","PrepareHost","Experiment","Host","Language","Distro","Settings"})
            Get<FrameworkElement>(k).IsEnabled=!busy;
        Btn("OpenResult").IsEnabled=Btn("OpenFolder").IsEnabled=!busy && File.Exists(Path.Combine(result,"index.html")) && result.Length>0;
        Btn("HostConfig").IsEnabled=Btn("LaunchHost").IsEnabled=!busy && File.Exists(Connection);
    }
    void Notify(string s) { MessageBox.Show(Window,s,"PyEIDORS 1.5",MessageBoxButton.OK,MessageBoxImage.Information); }
    void Open(string path)
    {
        try { Process.Start(new ProcessStartInfo(path) { UseShellExecute=true }); }
        catch (Exception ex) { Notify(ex.Message); }
    }
    string Folder(string title)
    {
        using(var dialog=new Forms.FolderBrowserDialog { Description=title,ShowNewFolderButton=true })
            return dialog.ShowDialog()==Forms.DialogResult.OK ? dialog.SelectedPath : null;
    }
    void Status(string text,double ratio)
    {
        var label=Get<TextBlock>("Status");
        label.Text=text; label.ToolTip=text;
        Get<ProgressBar>("Progress").Value=ratio;
    }
    void RunDemos()
    {
        if(busy) return;
        SelectTab(false);
        string runDir=Path.Combine(parent,"demo-"+DateTime.Now.ToString("yyyyMMdd-HHmmss-fff"));
        string args="-B -X utf8 -u "+Quote(FileAt(@"examples\api\demo.py"))+" --output "+Quote(runDir);
        RunProcess(FileAt(@"runtime\win64\python.exe"),args,false,runDir,
            Text("示例通过，点击“查看结果”浏览切面。","Demos passed. View the interactive results."),true);
    }
    void RunImage()
    {
        if(busy) return;
        plane=Get<ComboBox>("Mode").SelectedIndex;
        if(!int.TryParse(Get<TextBox>("Round").Text,NumberStyles.None,CultureInfo.InvariantCulture,out stop)
            || stop<(plane==1?116:145) || stop>549) {
            Notify(Text("请在标注的范围内输入目标轮次。","Enter a cycle within the indicated range.")); return;
        }
        int layers=Get<ComboBox>("Layers").SelectedIndex+2;
        bool verify=stop==549 && Get<CheckBox>("Verify").IsChecked==true;
        string runDir=Path.Combine(parent,DateTime.Now.ToString("yyyyMMdd-HHmmss-fff")+"-"+stop);
        try { Directory.CreateDirectory(runDir); }
        catch (Exception ex) { Notify(Text("请选择可写的输出目录。\n","Choose a writable output directory.\n")+ex.Message); return; }
        string args="-B -X utf8 -u "+Quote(FileAt(@"examples\eithost\reproduce.py"))+" --paper --output "+Quote(runDir)
            +" --block "+stop+" --layers "+layers;
        if(plane!=0) args+=plane==1?" --plane lower":" --plane upper";
        bool legacy=plane==0 && Get<CheckBox>("ArchiveKriging").IsChecked==true;
        if(legacy) args+=" --archive-kriging";
        if(!verify) args+=" --no-reference";
        if(archive.Length>0) args+=" --archive "+Quote(archive);
        string done=Text("重构完成，可查看结果。","Reconstruction complete. View the result.");
        if(verify) done=Text("重构完成，归档数值比对通过。","Reconstruction complete. Archive check passed.");
        if(verify && plane==0 && !legacy) done=Text("二维场核对通过，中间层采用稳定插值。","2D fields verified. Stable interpolation applied.");
        if(verify && legacy && layers!=5) done=Text("重构完成，二维场比对通过。自选层数不比对体数据。","Complete. 2D fields checked. Custom volume has no reference.");
        RunProcess(FileAt(@"runtime\win64\python.exe"),args,false,runDir,done);
    }
    void Prepare()
    {
        string distro=Get<TextBox>("Distro").Text.Trim();
        if(distro.Length>0 && !System.Text.RegularExpressions.Regex.IsMatch(distro,@"^[\p{L}0-9_.][\p{L}0-9 ._-]*$")){
            Notify(Text("请输入有效的 WSL 发行版名称。","Enter a valid distribution name."));return;
        }
        string args="-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "+Quote(FileAt(@"scripts\setup-eithost.ps1"))
            +" -ConfigDirectory "+Quote(configDir);
        if(distro.Length>0) args+=" -Distro "+Quote(distro);
        RunProcess(Path.Combine(Environment.SystemDirectory,@"WindowsPowerShell\v1.0\powershell.exe"),args,true,"",
            Text("后端自检通过。可选择 EitHost.App.exe 启动。","Self-test passed. You can now select EitHost.App.exe."));
    }
    void StartHost()
    {
        using(var pick=new Forms.OpenFileDialog { Filter="EitHost.App.exe|EitHost.App.exe",CheckFileExists=true }){
            string defaultGui=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","EitHost");
            if(File.Exists(Path.Combine(defaultGui,"EitHost.App.exe"))) pick.InitialDirectory=defaultGui;
            if(pick.ShowDialog()!=Forms.DialogResult.OK) return;
            try {
                var info=new ProcessStartInfo(pick.FileName) { UseShellExecute=false, WorkingDirectory=Path.GetDirectoryName(pick.FileName) };
                info.EnvironmentVariables["EITHOST_RECONSTRUCTION_CONFIG"]=Connection;
                Process.Start(info);
                Status(Text("已启动 EitHost，请在上位机中核对所选后端。","EitHost started. Check the selected backend in the application."),100);
            } catch(Exception ex) { Notify(ex.Message); }
        }
    }
    void ShowLog()
    {
        var note=new Window { Title=Text("运行日志","Log"), Width=725,Height=395,Owner=Window,WindowStartupLocation=WindowStartupLocation.CenterOwner };
        note.Content=new TextBox { FontFamily=new FontFamily("Consolas, Microsoft YaHei UI"), FontSize=14, Padding=new Thickness(14),
            Text=log.Length>0?log.ToString():Get<TextBlock>("Status").Text, IsReadOnly=true, TextWrapping=TextWrapping.Wrap,
            VerticalScrollBarVisibility=ScrollBarVisibility.Auto };
        note.ShowDialog();
    }
    void Report(string line)
    {
        if(line.StartsWith("@demo ")){
            string[] step=line.Split(' ');
            int n;
            if(step.Length==3 && int.TryParse(step[1],out n))
                Status(Text("开发示例 ","API demos ")+n+"/5   "+step[2],(n-1)*19+2);
        } else if(line.StartsWith("@progress ")){
            string[] v=line.Split(' ');
            if(v.Length==4){
                double n=Double.Parse(v[2],CultureInfo.InvariantCulture),length=Double.Parse(v[3],CultureInfo.InvariantCulture);
                double ratio=plane==0?((v[1]=="EIT-01"?0.0:0.5)+0.5*n/length):n/length;
                Status(v[1]+"    "+Text("已计算 ","Processed ")+v[2]+" / "+v[3]+Text(" 帧"," frames"),ratio*96);
            }
        } else {
            log.AppendLine(line);
            if(hostTab && line.StartsWith("[")) Status(line,0);
        }
    }
    async void RunProcess(string file,string args,bool install,string runDir,string success,bool demos=false)
    {
        if(busy) return;
        if(!install) result="";
        busy=true; log.Clear(); RefreshControls();
        var bar=Get<ProgressBar>("Progress");
        bar.IsIndeterminate=install;
        Status(install?Text("正在准备 WSL 和 Docker…","Preparing WSL and Docker…"):Text("正在载入有限元模型…","Loading the finite-element model…"),0);
        try {
            int exit=await Task.Run(delegate {
                var start=new ProcessStartInfo(file,args) { UseShellExecute=false, CreateNoWindow=true, WorkingDirectory=root,
                    RedirectStandardOutput=true, RedirectStandardError=true,
                    StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8 };
                start.EnvironmentVariables["PYEIDORS_RUNTIME_LABEL"]="windows-x64-portable";
                start.EnvironmentVariables["PYEIDORS_PROGRESS"]="1";
                foreach(string k in new[]{"OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"}) start.EnvironmentVariables[k]="1";
                using(var p=new Process { StartInfo=start }){
                    DataReceivedEventHandler receive=(s,e) => {
                        if(e.Data!=null) Window.Dispatcher.Invoke(new Action(delegate { Report(e.Data); }));
                    };
                    p.OutputDataReceived+=receive;p.ErrorDataReceived+=receive;
                    p.Start();p.BeginOutputReadLine();p.BeginErrorReadLine();p.WaitForExit();
                    return p.ExitCode;
                }
            });
            if(exit!=0 || !(install?File.Exists(Connection):File.Exists(Path.Combine(runDir,"index.html"))))
                throw new InvalidOperationException(Text("操作未完成。点击运行日志查看详细信息。","Operation failed. Open the log for details."));
            if(!install) { result=runDir;log.AppendLine(result); }
            Status(success,100);
        } catch(Exception ex) {
            log.AppendLine(ex.Message);
            string message=ex.Message;
            string raw=log.ToString();
            if(raw.Contains("Docker Desktop") || raw.Contains("Docker CLI"))
                message=Text("请先启动 Docker Desktop，选择 Linux 容器，再准备后端。","Start Docker Desktop in Linux containers mode and retry.");
            else if(raw.Contains("WSL distribution") || raw.Contains("wsl.exe"))
                message=Text("未找到可用的 WSL2 发行版。请检查 Ubuntu 和运行日志。","Check your WSL2 distribution and the log.");
            else if(!install && !demos && archive.Length>0)
                message=Text("请核对归档数据和轮次。详细原因见运行日志。","Check the Data folder and cycle. See log for details.");
            Status(message,0);
        } finally { busy=false;bar.IsIndeterminate=false;RefreshControls(); }
    }
    [STAThread] public static void Main()
    {
        try {
            var app=new Application();
            app.Run(new Launcher().Window);
        } catch(Exception ex) { MessageBox.Show(ex.GetBaseException().Message,"PyEIDORS 1.5"); }
    }
}
