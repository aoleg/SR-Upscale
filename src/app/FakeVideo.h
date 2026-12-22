// A stand-in for the video module (VideoJob.h), for the unit tests and for the app until its adapter to the module
// exists: no FFmpeg and no GPU. Its jobs advance on a timer, keep the same files on disk as real jobs (a job file, an
// output being made, the list of unfinished jobs) and so survive a restart of the app and a kill.
//
// A fake video is a small text file with a video extension:
//   srup-fake-video
//   width=640
//   height=360
//   rate=25            frames per second (a whole number)
//   frames=250
//   speed=50           frames a job makes per second
//   audio=1
//   mp4_cannot_hold_audio=0
//   before=<folder>    optional: the source's frames from a folder of pictures (else frames with their number drawn in)
//   after=<folder>     optional: the output's frames from a folder of pictures
// Its outputs are text files too: the job's progress is the number of frames written in whole pieces of one second.
// Dropping the process loses what is in hand since the last whole piece, as a crash loses it with the real writer.
#pragma once

#include "VideoJob.h"

namespace srup_app
{
    struct FakeVideoSpec
    {
        int32_t width = 640;
        int32_t height = 360;
        int32_t rate = 25;
        int64_t frames = 250;
        double speed = 50;
        bool audio = true;
        bool mp4CannotHoldAudio = false;
        std::wstring beforeFolder, afterFolder;
    };

    bool WriteFakeVideo(std::wstring const& path, FakeVideoSpec const& spec);
    bool ReadFakeVideo(std::wstring const& path, FakeVideoSpec& spec);

    // `listFolder`: where the list of unfinished jobs is kept ("unfinished-videos.txt").
    std::unique_ptr<VideoBackend> MakeFakeVideoBackend(std::wstring const& listFolder);
}
