// What the Settings dialog asks of the main window about the models folder, the VAE folder, the model list and the
// downloads (UI design 7 and 8): the window owns them, the dialog shows them and passes the user's actions on.
#pragma once

#include "Downloader.h"
#include "ModelCatalog.h"

#include <functional>
#include <optional>

namespace srup_app
{
    // Texts shared by the window and the dialog (MainWindow.Models.cpp).
    std::wstring DownloadName(OfficialId id);          // "INT8 model"
    std::wstring DownloadCommandText(OfficialId id);   // "Download INT8 model (4.0 GB)..."
    std::wstring DownloadStatusText(Downloader::Status const& s); // "INT8 model: 1.4 of 4.0 GB, 48 MB/s, about 1 min left"

    struct ModelsHost
    {
        virtual ModelCatalog const& Catalog() const = 0;
        virtual ModelFile const* Selected() const = 0;     // the model chosen in the main window, or none
        virtual bool CatalogPending() const = 0;           // a scan is running
        virtual bool Installed(OfficialId id) const = 0;   // the official file (or, for the VAE, any VAE) is in the list
        virtual std::optional<Downloader::Status> DownloadState(OfficialId id) const = 0;
        virtual void StartDownload(OfficialId id) = 0;     // a model also fetches the VAE when none is found
        virtual void PauseDownload(OfficialId id) = 0;
        virtual void CancelDownload(OfficialId id) = 0;
        virtual void ChangeModelsFolder(std::wstring const& folder) = 0; // empty: the application's own models folder
        virtual void ChangeVaeFolder(std::wstring const& folder) = 0;    // empty: found automatically again
        virtual void RescanModelsNow() = 0;
        // One listener (the open dialog): called with true when the list changed, false for download progress only.
        virtual void SetModelsListener(std::function<void(bool catalogChanged)> listener) = 0;

    protected:
        ~ModelsHost() = default;
    };
}
