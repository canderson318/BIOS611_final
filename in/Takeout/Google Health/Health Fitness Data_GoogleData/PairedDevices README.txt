Paired Devices Data Export

The Paired Devices category includes the devices that are currently paired to your Google Health account.

Files Included:
----------

PairedDevices.csv

Each entry represents a device that is currently paired to your Google Health account:

    device_id                       - Unique identifier of the device
    wire_id                         - Identifier the device uses when communicating with the app
    serial_number                   - Serial number of the paired device
    serial_number_alias             - Alternative serial number of the device, if any
    device_name                     - Name of the device model (e.g. Pixel Watch 2). Empty if the device model has no public name
    firmware_version                - Firmware version reported by the device during its most recent sync
    activation_date                 - Date and time when the device was activated, in UTC (format: YYYY-MM-DDTHH:MM:SSZ)
    enabled                         - Whether the device is enabled for use (true or false)
    flags                           - Semicolon-separated list of flags associated with the device
    impairment_status               - Impairment status of the device (DEFAULT or IMPAIRED)
    created_timestamp               - Date and time when the device record was created, in UTC (format: YYYY-MM-DDTHH:MM:SSZ)
    last_updated_timestamp          - Date and time when the device record was last updated, in UTC (format: YYYY-MM-DDTHH:MM:SSZ)
