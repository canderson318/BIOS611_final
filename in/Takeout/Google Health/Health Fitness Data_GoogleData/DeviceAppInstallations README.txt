Device App Installations

The below section is dedicated to the apps and clock faces installed, or
selected for installation, on your devices and the permissions you granted to
them.

All dates and times are in UTC, formatted as YYYY-MM-DDTHH:MM:SSZ.

Files Included:
----------

DeviceAppInstallations.csv

One row for each app or clock face on each of your devices:

    device_wire_id                  - Identifier of the device the app is installed on
    app_id                          - Unique identifier (UUID) of the app or clock face
    app_source                      - Where the app comes from: 'service' (app gallery), 'side loaded' (developer install), or 'built in' (preinstalled)
    installed_build_id              - Identifier of the app build currently installed on the device
    staged_build_id                 - Identifier of the app build transferred to the device but not yet installed
    failed_build_id                 - Identifier of the app build that last failed to install
    desired_build_id                - Identifier of the app build that should be installed on the device
    desired_state                   - Requested state of the app on the device, 'install' or 'remove'
    last_installed_build_type       - Type of the last installed app build, 'light' or 'heavy'
    install_flags                   - Semicolon-separated list of installation flags
    permissions                     - Semicolon-separated list of permissions requested by the app, each as 'permission_name=granted' (true or false)
    device_state_updated            - Date and time (UTC) when the device last reported the state of the app
    desired_state_updated           - Date and time (UTC) when the requested state of the app last changed
    permissions_updated             - Date and time (UTC) when the app permissions last changed
    created_timestamp               - Date and time (UTC) when the record was created
    last_updated_timestamp          - Date and time (UTC) when the record was last updated
