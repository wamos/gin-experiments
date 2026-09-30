{
  description = "Environment for the figure and analysis scripts";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python3.withPackages (ps: [ ps.matplotlib ps.numpy ps.pandas ]);
        tex = pkgs.texlive.combine {
          inherit (pkgs.texlive) scheme-basic type1cm underscore dvipng
            libertine mathastext fontaxes xkeyval newtx;
        };
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [ python tex ];
          shellHook = ''
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib"
          '';
        };
      }
    );
}
