-- Finder entry point for the offline CLI. The reference is never saved to the voice library.
on convertAudio(cli, sourceFile, referenceFile, outputFile)
    do shell script (quoted form of cli & " convert " & quoted form of sourceFile & " " & quoted form of outputFile & " --reference " & quoted form of referenceFile & " --authorized")
end convertAudio

on run argv
    set cli to item 1 of argv
    try
        activate
        set sourceFile to choose file with prompt "选择要变声的 WAV 音频" of type {"wav"}
        set referenceFile to choose file with prompt "选择本人或已获授权的参考 WAV，至少 5 秒" of type {"wav"} default location (path to downloads folder)
        display dialog "确认你有权使用这段参考音？将使用开头 5 秒在本机转换，不保存音色。" with title "Voice Mocker v0.1" buttons {"取消", "确认并继续"} default button "确认并继续" cancel button "取消"
        set outputFile to choose file name with prompt "保存转换结果，请使用新文件名" default name ("Voice Mocker " & (do shell script "/bin/date +%Y%m%d-%H%M%S") & ".wav") default location (path to downloads folder)
        set outputPath to POSIX path of outputFile
        if outputPath does not end with ".wav" then set outputPath to outputPath & ".wav"
        my convertAudio(cli, POSIX path of sourceFile, POSIX path of referenceFile, outputPath)
        display dialog ("转换完成" & return & outputPath) with title "Voice Mocker v0.1" buttons {"完成", "显示文件"} default button "显示文件"
        if button returned of result is "显示文件" then do shell script ("/usr/bin/open -R " & quoted form of outputPath)
    on error messageText number errorNumber
        if errorNumber is not -128 then display alert "转换未完成" message messageText as warning
    end try
end run
