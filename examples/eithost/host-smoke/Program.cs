using System.Diagnostics;
using System.Text.Json;
using EitHost.Core.Diagnostics.ElectrodeContact;
using EitHost.Core.Reconstruction;
using EitHost.Core.Storage.Catalog;
using EitHost.Core.Storage.Hdf5;
using PureHDF;

if (args.Length < 2)
    throw new ArgumentException("EitSmoke <distro> </absolute/path/to/PyEIDORS> [profile]");

var distro = args[0];
var repository = args[1];
string CaseFile(string name) => Path.IsPathFullyQualified(repository)
    ? Path.Combine(repository, "examples", "eithost", "case", name)
    : WslPathMapper.ToWslUncPath(distro, repository + "/examples/eithost/case/" + name);
var dataRoot = Directory.CreateTempSubdirectory("PyEIDORS 15 实验 ");
Console.WriteLine($"Isolated DataRoot = {dataRoot.FullName}");
var layout = DataRootLayout.Create(dataRoot.FullName);
var meshes = new GlobalReconstructionMeshStore(layout, new DerivedArtifactHdf5Writer());
var manifest = WslPyEidorsBackendManifest.LoadSnapshotOrThrow(distro, repository);
var options = WslPyEidorsBackendManifest.ResolveConfiguredOrDefault(
    new WslPyEidorsReconstructionOptions(distro, repository, layout.BackendExchangeDirectory,
        args.Length > 2 ? args[2] : ""), manifest);
Console.WriteLine($"Profile = {options.BackendProfile}");
var now = DateTimeOffset.UtcNow;
var samples = new Dictionary<string, (Guid Run, DateTimeOffset Stamp, int Epoch)>();
var complex = options.ComplexPrecision != null;
var paper = options.BackendProfile is "docker-pyeidors-1.5" or "cpu-paper";
var cellCount = paper ? 2650 : 3806;
var nodeCount = paper ? 1398 : 1976;
using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(2));
var ct = timeout.Token;

static void Check(bool ok, string message)
{
    if (!ok) throw new InvalidOperationException(message);
}

RealtimeReconstructionRequest Input(string plane, int index = 549,
    bool persist = false, string route = "noser_rm", string? mode = null, bool reset = false)
{
    var path = CaseFile(plane + ".h5");
    using var f = H5File.OpenRead(path);
    double[] Read(string key) => f.Dataset("/blocks/00000549/input/" + key + "_208").Read<double[]>();
    var reference = Read("reference_voltage");
    var target = Read("target_voltage");
    var weight = Read("measurement_weight");
    var label = plane == "lower" ? "EIT-01" : "EIT-02";
    const string run = "/blocks/00000549/metadata/run/";
    samples[label] = (Guid.Parse(f.Dataset(run+"experiment_run_id").Read<string>()),
        DateTimeOffset.Parse(f.Dataset(run+"acquired_at_utc").Read<string>()), 2);
    return new RealtimeReconstructionRequest(label, index, now, reference, target, 3125, 20, 0.08,
        paper ? 0.01 : 0.1, persist, route, measurementWeight208: weight,
        dynamicKalman: mode == null ? null : new RealtimeDynamicKalmanOptions(label, mode, resetSession: reset, mode: mode))
    {
        BoundMesh = meshes.GetWorkerMesh(),
        ComplexMeasurements = complex ? new BoundaryVoltagePhasors(
            reference, new double[208], target, target.Zip(reference, (a,b) => (a-b)*0.4).ToArray()) : null
    };
}

void Verify(RealtimeReconstructionResult frame)
{
    Check(frame.Succeeded && !frame.UsesLegacyMeshContract && frame.ParameterEntity == "cell", "mesh contract");
    Check(frame.Conductivity.Length == cellCount && frame.NodeCoords.GetLength(0) == nodeCount, "mesh shape");
    Check(frame.MeasuredVoltageFit208?.Length == 208 && frame.SimulatedVoltageFit208?.Length == 208, "208 fit");
    Check(frame.WeightedSystemConditionNumber > 0, "condition number");
    Check(frame.ContactJacobian?.GetLength(0) == (complex ? 416 : 208) &&
          frame.ContactJacobian.GetLength(1) == 16, "contact Jacobian: " + frame.ContactJacobianStatus);
    if (complex)
    {
        Check(frame.ImaginaryAdmittivity?.Length == cellCount && frame.ImaginaryAdmittivity.Any(x => x != 0), "imaginary admittivity");
        Check(frame.MeasuredVoltageFitImaginary208?.Length == 208 && frame.SimulatedVoltageFitImaginary208?.Length == 208, "complex fit");
    }
    meshes.Ensure(Guid.NewGuid(), now, frame.NodeCoords, frame.CellConnectivity,
        frame.Conductivity.Length, frame.GetMeshIndexMetadata());
}

await using var backend = new WslPyEidorsReconstructionBackend(options);
var lower = await backend.ReconstructAsync(Input("lower"), ct);
Verify(lower);
Console.WriteLine($"Memory lower min Δσ = {lower.MinConductivity - 1:G12}");
var upper = await backend.ReconstructAsync(Input("upper", persist: true), ct);
Verify(upper);
Check(File.Exists(upper.OutputHdf5Path), "retained HDF5");
Console.WriteLine($"File upper min Δσ = {upper.MinConductivity - 1:G12}");
var tol = options.ComplexPrecision == "complex64" ? 2e-7 : 1e-9;
Check(Math.Abs(lower.MinConductivity - 1 + (paper ? 0.022686455653468163 : 0.009161084357797203)) < tol, "lower static reference");
Check(Math.Abs(upper.MinConductivity - 1 + (paper ? 0.02292428148698822 : 0.005749146287516556)) < tol, "upper static reference");

var sequence = await backend.ReconstructSequenceAsync(
    [Input("lower", 550, mode:"fast_image", reset:true), Input("lower", 551, mode:"fast_image")], ct);
foreach (var frame in sequence) Verify(frame);
Check(sequence[0].DynamicKalmanAction == "initialize" && sequence[1].DynamicKalmanAction == "update" &&
      sequence[1].DynamicKalmanTotalLatencyFrames == 2 && sequence[1].DynamicKalmanUpdateCount == 2 &&
      sequence[1].RawConductivity?.Length == cellCount && (!complex || sequence[1].RawImaginaryAdmittivity?.Length == cellCount),
      "sequence and Kalman");
foreach (var route in new[] { "laplace_rm", "curvature_rm" })
    Verify(await backend.ReconstructAsync(Input("lower", 552, route:route), ct));
Console.WriteLine("Sequence, Kalman, contact Jacobian, all three RM routes passed");

var lo = new LayeredPseudo3dSource("EIT-01", samples["EIT-01"].Stamp, lower);
var hi = new LayeredPseudo3dSource("EIT-02", samples["EIT-02"].Stamp, upper);
var req = LayeredPseudo3dInterpolator.CreateKrigingRequest(lo, hi);
await using var pseudo = new WslPyEidorsReconstructionBackend(options);
var result = await pseudo.InterpolatePseudo3dAsync(req, ct);
var volume = LayeredPseudo3dInterpolator.ComposeKriging(lo, hi, req, result);
Check(volume.DisplayLayerCount == 5 && volume.Conductivity.Length == 4*cellCount*3 &&
      volume.MeanRelativeVariance is > 0 and <= 1, "pseudo volume");
using var doc = JsonDocument.Parse(result.MetadataJson);
Check(doc.RootElement.GetProperty("algorithm").GetString() == LayeredPseudo3dVolume.KrigingAlgorithmId, "algorithm provenance");
Console.WriteLine($"Kriging, {volume.DisplayLayerCount} layers, {volume.Conductivity.Length} tetrahedra, variance {volume.MeanRelativeVariance:G5}");
// Use an isolated archive, without claiming live acquisition or inventing scan stamps.
Pseudo3dArchiveSource Source(LayeredPseudo3dSource src) =>
    new(samples[src.SetLabel].Run, src.SetLabel, src.Result.BlockNumber,
        0, 0, src.AcquiredAt, samples[src.SetLabel].Epoch, 0, "", "");
var meta = new Pseudo3dArchiveMetadata(Source(lo), Source(hi), 1, volume.Algorithm, volume.AlgorithmProvenance,
    volume.ReconstructionScaleStatus, volume.ReconstructionScaleProvenance, volume.NormalizedHeight,
    volume.DisplayLayerCount, "model-relative", "offline integration test");
var archive = new Pseudo3dArchiveStore();
var archiveRoot = Directory.CreateTempSubdirectory("EitHost Pair ");
Console.WriteLine($"Isolated HDF5 archive = {archiveRoot.FullName}");
var path = Path.Combine(archiveRoot.FullName, "paired.h5");
var key = archive.Write(path, meta, volume);
var replay = archive.Read(path, key).ToVolume();
Check(replay.DisplayLayerTriangleConductivity.Cast<double>().SequenceEqual(result.DisplayLayerValues.Cast<double>()) &&
      replay.DisplayLayerTriangleRelativeVariance!.Cast<double>().SequenceEqual(result.RelativeVariance.Cast<double>()) &&
      replay.AlgorithmProvenance == result.MetadataJson, "archive replay");
Console.WriteLine($"Reopened saved means, variances and provenance, skew = {replay.PairSkew.TotalMilliseconds} ms");
var timer = Stopwatch.StartNew();
var leftRequest = Input("lower");
var rightRequest = Input("upper");
var times = new List<double>();
var interpolationTimes = new List<double>();
for (int i = 0; i < 10; i++)
{
    timer.Restart();
    var a = await backend.ReconstructAsync(leftRequest, ct);
    var b = await backend.ReconstructAsync(rightRequest, ct);
    var warm = LayeredPseudo3dInterpolator.CreateKrigingRequest(lo with { Result = a }, hi with { Result = b });
    var interpolationStart = timer.Elapsed.TotalMilliseconds;
    var reply = await pseudo.InterpolatePseudo3dAsync(warm, ct);
    interpolationTimes.Add(timer.Elapsed.TotalMilliseconds - interpolationStart);
    timer.Stop();
    Check(reply.DisplayLayerValues.Cast<double>().SequenceEqual(result.DisplayLayerValues.Cast<double>()), "reused plan");
    times.Add(timer.Elapsed.TotalMilliseconds);
}
Console.WriteLine($"Repeated fixed pair, two inverse calls plus Kriging (ms): {string.Join(", ",times.Select(t=>t.ToString("F1")))}");
times.Sort();
interpolationTimes.Sort();
double Median(List<double> values) => (values[4] + values[5]) / 2;
Console.WriteLine($"Median fixed pair {Median(times):F2} ms, including Kriging IPC {Median(interpolationTimes):F2} ms");
await using var single = new WslPyEidorsOneShotReconstructionBackend(options);
var control = await single.ReconstructAsync(Input("lower"), ct);
Verify(control);
Check(control.Conductivity.Zip(lower.Conductivity, (a,b)=>Math.Abs(a-b)).Max()<tol, "one-shot agreement");
if (paper)
{
    // Replay the complete windows through EitHost.Core without giving the
    // worker access to the reference fields or to an experimental DataRoot.
    async Task<LayeredPseudo3dSource> RunPlane(string plane, string label)
    {
        using var input = H5File.OpenRead(CaseFile("paper_inputs.h5"));
        var key = "/" + plane + "/";
        var reference = input.Dataset(key + "reference").Read<double[]>();
        var targets = input.Dataset(key + "target").Read<double[,]>();
        var weights = input.Dataset(key + "weights").Read<double[,]>();
        var ticks = input.Dataset(key + "unix_ticks").Read<long[]>();
        var blocks = input.Dataset(key + "block").Read<long[]>();
        var bound = meshes.GetWorkerMesh();
        double[] Row(double[,] m, int i)
        {
            var row = new double[208];
            Buffer.BlockCopy(m,i*208*sizeof(double),row,0,208*sizeof(double));
            return row;
        }
        RealtimeReconstructionRequest Request(int i) =>
            new(label,checked((int)blocks[i]),DateTimeOffset.UnixEpoch.AddTicks(ticks[i]),
                reference,Row(targets,i),9999.275207519531,19.99638057231903,0.08,0.01,
                measurementWeight208:Row(weights,i),
                dynamicKalman:new RealtimeDynamicKalmanOptions("paper-"+label,"epoch2",
                    resetSession:i==0,mode:"fast_image")) { BoundMesh = bound };

        RealtimeReconstructionResult? last=null;
        foreach(var chunk in Enumerable.Range(0,blocks.Length).Chunk(32))
        {
            var reply=await backend.ReconstructSequenceAsync(chunk.Select(Request).ToArray(),ct);
            Check(reply.Count==chunk.Length && reply[^1].DynamicKalmanUpdateCount==chunk[^1]+1,
                "continuous history " + plane);
            last=reply[^1];
        }
        if(last is null || last.BlockNumber!=549 || last.RawConductivity is null)
            throw new InvalidDataException("Missing block 549");
        var score=EcdCwrImageQualityEstimator.ReconstructionFitQuality(
            last.VoltageFitResidualNorm,last.VoltageFitRelativeResidual,last.VoltageFitCosineSimilarity,
            last.VoltageFitResidualL1Norm,last.VoltageFitRelativeL1Residual,last.VoltageFitResidualLinfNorm,
            last.VoltageFitMeasuredNorm,last.VoltageFitSimulatedNorm,last.VoltageFitR2,last.ReconstructionConductivityRange);
        Console.WriteLine($"{label} {blocks.Length} updates, quality {score:G10}, gain {last.DynamicKalmanGainMean:G10}");
        Check(score.HasValue,"missing fit quality");
        return new LayeredPseudo3dSource(label,DateTimeOffset.UnixEpoch.AddTicks(ticks[^1]),
            last with { ImageQualityScore = score });
    }
    var filteredLower=await RunPlane("lower","EIT-01");
    var filteredUpper=await RunPlane("upper","EIT-02");
    var paperRequest=LayeredPseudo3dInterpolator.CreateKrigingRequest(filteredLower,filteredUpper);
    var calculated=await pseudo.InterpolatePseudo3dAsync(paperRequest,ct);
    var display=LayeredPseudo3dInterpolator.ComposeKriging(filteredLower,filteredUpper,paperRequest,calculated);
    Check(display.Conductivity.Length==31800,"paper volume topology");
    // Until this point only measured inputs have been read.
    using var expected=H5File.OpenRead(CaseFile("paper_reference.h5"));
    void Compare(string name, Array output, double tolerance=1e-9)
    {
        var target=expected.Dataset("/"+name).Read<double[]>();
        var deviation=output.Cast<double>().Zip(target,(a,b)=>Math.Abs(a-b)).Max();
        Console.WriteLine($"{name} max absolute error {deviation:G5}");
        Check(target.Length==output.Length && deviation<tolerance,name);
    }
    foreach(var (name,src) in new[]{("lower",filteredLower),("upper",filteredUpper)})
    {
        Compare(name+"/raw_conductivity",src.Result.RawConductivity!);
        Compare(name+"/conductivity",src.Result.Conductivity);
        Compare(name+"/image_quality_score",new double[]{src.Result.ImageQualityScore!.Value});
    }
    using var provenance=JsonDocument.Parse(calculated.MetadataJson);
    Check(provenance.RootElement.GetProperty("interpolation_mode").GetString()=="stable" &&
          provenance.RootElement.GetProperty("neighborhood_size").GetInt32()==3 &&
          provenance.RootElement.GetProperty("guarded_values").GetInt32()==0, "stable interpolation");
    double Jump(double[,] fields,int layer)
    {
        var owners=new Dictionary<(int,int),int>();
        int count=0;
        double sum=0;
        for(int i=0;i<paperRequest.CellConnectivity.GetLength(0);i++)
        for(int edge=0;edge<3;edge++)
        {
            int a=paperRequest.CellConnectivity[i,edge], b=paperRequest.CellConnectivity[i,(edge+1)%3];
            var pair=(Math.Min(a,b),Math.Max(a,b));
            if(owners.TryAdd(pair,i)) continue;
            double diff=fields[layer,i]-fields[layer,owners[pair]];
            sum+=diff*diff;
            count++;
        }
        return Math.Sqrt(sum/count);
    }
    var before=Jump(expected.Dataset("/values").Read<double[,]>(),2);
    var after=Jump(calculated.DisplayLayerValues,2);
    Console.WriteLine($"Mid-plane shared-edge RMS, archive {before:G5}, stable {after:G5}");
    Check(after < 0.3*before && after>0, "mid-plane continuity");
    Check(display.MeanRelativeVariance is > 0 and <= 1, "stable variance");
    // Historical interior values are verified separately by measurements.py --verify.
    Compare("display_z",display.DisplayLayerZ);
}
Console.WriteLine("PASS");
