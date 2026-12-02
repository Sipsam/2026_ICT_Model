param([Parameter(Mandatory=$true)][string]$Manifest)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SelectVoice('Microsoft Heami Desktop')
    $voice.Rate = 0
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
        48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($cue in (Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json)) {
        $voice.SetOutputToWaveFile($cue.file, $format)
        $voice.Speak([string]$cue.text)
        $voice.SetOutputToNull()
    }
} finally {
    $voice.Dispose()
}
