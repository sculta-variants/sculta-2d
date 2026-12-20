{
  description = "sculta-2d — Pure-Rust constraint-driven 2D figures, plans, and diagrams";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (system: pkgs:
        let
          isDarwin = pkgs.stdenv.hostPlatform.isDarwin;
        in
        {
          default = pkgs.mkShell {
            name = "sculta-2d-dev";

            packages = with pkgs; [
              rustc
              cargo
              clippy
              rustfmt
              rust-analyzer
              cargo-nextest
              pkg-config
              git
              ripgrep
              jq
            ];

            shellHook = pkgs.lib.optionalString isDarwin ''
              export CARGO_HTTP_MULTIPLEXING=false
            '';
          };
        });
    };
}
