std::string extensions[] = {".txt", ".cpp", ".html", ".js", ".css", ""};
for (const auto& ext : extensions) {
    std::string full_path = filename + ext;
    file.open(full_path);
    if (file.is_open()) {
        file_found = true;
        break;
    }
    file.clear(); // Reset error state for next attempt
}
