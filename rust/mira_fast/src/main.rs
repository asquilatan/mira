mod inventory;
mod pgn;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "inventory" {
        inventory::run_inventory_cmd(&args[2..]);
        return;
    }
    eprintln!(
        "Usage: mira_fast inventory <pgn_path> [--json-out PATH] [--sha256 HEX] [--default-month YYYY-MM] [--include-forced]"
    );
    std::process::exit(2);
}
