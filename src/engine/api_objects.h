// The C interface's image and job objects, shared by the files that implement the interface.
#pragma once

#include <memory>
#include <string>

#include "image_io.h"
#include "job.h"
#include "metadata.h"
#include "srup.h"

struct srup_image {
    srup::RgbImage img;
    std::string sha256;
    srup::SourceMetadata meta;  // from the file's bytes (srup_image_load only)
};

struct srup_job {
    std::unique_ptr<srup::Job> job;
};

struct srup_tile {
    srup::SharedTile tile;
};
