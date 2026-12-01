mod inventory;
mod pgn;
mod shards;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "inventory" {
        inventory::run_inventory_cmd(&args[2..]);
        return;
    }
    if args.len() >= 3 && args[1] == "encode-shards" {
        shards::run_encode_shards_cmd(&args[2..]);
        return;
    }
    eprintln!(
        "Usage: mira_fast <inventory|encode-shards> <pgn_path> [options]"
    );
    std::process::exit(2);
}
