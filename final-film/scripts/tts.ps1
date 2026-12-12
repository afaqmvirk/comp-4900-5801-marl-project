# Speak each narration segment with a local Windows voice and record when each word starts.
# Run with Windows PowerShell 5.1 (System.Speech): powershell.exe -File tts.ps1 -Jobs jobs.json -Out timings.json
param([string]$Jobs, [string]$Out, [string]$Voice = "Microsoft David Desktop", [int]$Rate = 0)
Add-Type -AssemblyName System.Speech
$code = @"
using System;
using System.Speech.Synthesis;
using System.Speech.AudioFormat;
using System.Text;
public static class FilmTts {
  public static string Speak(string text, string wav, string voice, int rate) {
    using (var s = new SpeechSynthesizer()) {
      s.SelectVoice(voice);
      s.Rate = rate;
      var sb = new StringBuilder();
      s.SpeakProgress += (o, e) => { lock (sb) { sb.Append(e.CharacterPosition).Append('\t').Append(e.CharacterCount).Append('\t').Append(e.AudioPosition.TotalMilliseconds).Append('\n'); } };
      // Native format on purpose: with a forced format, SpeakProgress reports word times scaled by the rate ratio.
      s.SetOutputToWaveFile(wav);
      s.Speak(text);
      s.SetOutputToNull();
      System.Threading.Thread.Sleep(50);
      lock (sb) { return sb.ToString(); }
    }
  }
}
"@
Add-Type -TypeDefinition $code -ReferencedAssemblies System.Speech
$list = Get-Content $Jobs -Raw -Encoding UTF8 | ConvertFrom-Json
$result = @{}
foreach ($j in $list) { $result[$j.id] = [FilmTts]::Speak($j.text, $j.wav, $Voice, $Rate) }
$result | ConvertTo-Json | Set-Content $Out -Encoding UTF8
