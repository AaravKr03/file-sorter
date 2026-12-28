fn main() {
    #[cfg(windows)]
    {
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "File Sorter");
        res.set("FileDescription", "File Sorter — Sort. Simplify.");
        res.compile().expect("Failed to embed Windows icon resource");
    }
}
