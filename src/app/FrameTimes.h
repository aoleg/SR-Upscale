// How evenly the viewer draws, in numbers: every few seconds of drawing one line of times. Only where a file frame-times.txt lies beside the
// program (SRUpscale.exe), to which the lines are added; without it nothing is measured. Times only: no names, no paths, no pictures.
// The word "normal" as the file's first line: the thread that draws stays at normal priority, for a comparison.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace srup_app
{
    class FrameTimes // of the thread that draws
    {
    public:
        enum class Kind
        {
            Wait, // from the request of a frame to its start: also what else kept the thread
            Draw, // the frame itself
            Lay,  // a finished part taken into the picture, between the frames
        };
        void Open(std::wstring const& file); // stays off when the file is not there
        ~FrameTimes() { Write(); }
        bool On() const { return !m_file.empty(); }
        bool Compares() const { return m_compares; } // the word is there
        void Took(Kind kind, double ms);
        void Write(); // what there is so far
        // The line for so many seconds, "" without anything.
        static std::string Line(double seconds, bool normal, std::vector<double> const& wait, std::vector<double> const& draw, std::vector<double> const& lay);

        // The time of its block, unless it is off.
        class Scope
        {
        public:
            Scope(FrameTimes& times, Kind kind) : m_times(times), m_kind(kind) {}
            ~Scope()
            {
                if (m_times.On()) m_times.Took(m_kind, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_from).count());
            }
            Scope(Scope const&) = delete;
            Scope& operator=(Scope const&) = delete;

        private:
            FrameTimes& m_times;
            Kind const m_kind;
            std::chrono::steady_clock::time_point const m_from = std::chrono::steady_clock::now();
        };

    private:
        std::wstring m_file;
        bool m_compares = false;
        std::chrono::steady_clock::time_point m_from;
        std::vector<double> m_times[3];
    };

    FrameTimes& Frames(); // the one of the application
}
